"""IgorLM Settings in a terminal: `igorlmctl tui [panel]` (feature_settings_tui Phase 3,
FR-1, FR-2, FR-13, NFR-2, D-T2 = A, D-T6 = A).

For server-only hosts reached over SSH: the four Settings tabs (Models, Model catalog,
LM Studio, About) of the daemon on 127.0.0.1:<IGORLM_DAEMON_PORT or 1236>, through the same
Settings API the page uses (settings_client). This is the only TUI module that imports curses;
the state (tui_model) and the frames (tui_view) are plain functions.

The loop runs on the main thread, which alone touches curses: it reads a key (100 ms timeout),
drains the worker's answers, feeds the reducer, and draws the reducer's frame. One daemon
worker thread runs the Fetch/Post effects through settings_client and posts tagged answers on a
queue; a superseded request is skipped before it is sent. `q` returns from the loop at once:
the worker is a daemon thread, so a hung request cannot hold the exit (NFR-2). curses.wrapper
restores the terminal on every way out.

Before curses starts, a missing TTY, an unusable TERM or a Python without curses is refused
with a message, the credit and exit code 2. Colour is never used (NO_COLOR holds), ESC is
recognised within 25 ms, and a full repaint happens whenever the screen changes kind (another
tab, an overlay, the down screen), so the credit is redrawn with it.

Run: python3 -m igorlm.settings_tui [models|catalog|lmstudio|about]
"""
from __future__ import annotations

import argparse
import copy
import locale
import os
import queue
import sys
import threading
import time
from typing import Any, NoReturn

if __package__ in (None, ""):          # run as a file: make `igorlm` importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from igorlm import model_select as ms  # noqa: E402
from igorlm import settings_client as sc  # noqa: E402
from igorlm import tui_model as tm  # noqa: E402
from igorlm import tui_view as tv  # noqa: E402
from igorlm.credit import CREDIT  # noqa: E402

try:
    import curses
except ImportError:                    # a minimal Python without _curses: refused in main()
    curses = None  # type: ignore[assignment]

EXIT_REFUSED = 2
EXIT_INTERRUPTED = 130
EXIT_FAULT = 1
KEY_TIMEOUT_MS = 100
ESC_DELAY_MS = 25
ESC_BURST_MAX = 32                     # bytes read after an ESC to complete its sequence


def alternative() -> str:
    """The browser path for a host where the TUI cannot run: an ssh tunnel to its port."""
    try:
        port = sc.daemon_port()
    except ValueError:                         # IGORLM_DAEMON_PORT out of 0-65535
        port = ms.DEFAULT_DAEMON_PORT
    return (f"Or use the Settings page from another machine through SSH: ssh -L "
            f"{port}:127.0.0.1:{port} <this host>, then open http://127.0.0.1:{port}/settings "
            "there. Never widen the daemon's bind to reach it remotely.")


def _curses_keys() -> dict[int, str]:
    """curses' key codes as tui_model key names."""
    names = {"KEY_UP": "up", "KEY_DOWN": "down", "KEY_LEFT": "left", "KEY_RIGHT": "right",
             "KEY_HOME": "home", "KEY_END": "end", "KEY_PPAGE": "pgup", "KEY_NPAGE": "pgdn",
             "KEY_BTAB": "btab", "KEY_BACKSPACE": "backspace", "KEY_DC": "delete",
             "KEY_ENTER": "enter", "KEY_IC": "insert", "KEY_FIND": "home", "KEY_SELECT": "end",
             "KEY_A1": "home", "KEY_C1": "end", "KEY_A3": "pgup", "KEY_C3": "pgdn"}
    return {getattr(curses, k): v for k, v in names.items() if hasattr(curses, k)}


# ---- refusals before curses starts ------------------------------------------------------
def _refuse(why: str) -> int:
    """Print why the TUI does not start, the browser alternative and the credit; exit 2."""
    print(f"igorlmctl tui: {why}\n{alternative()}\n{CREDIT}", file=sys.stderr)
    return EXIT_REFUSED


def terminal_problem() -> str | None:
    """Why this process cannot run the TUI, or None: no TTY, no curses, an unusable TERM."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return "the Settings TUI needs a terminal (stdin and stdout must be a TTY)"
    if curses is None:
        return "this Python has no curses module, so the Settings TUI cannot run in a terminal"
    term = os.environ.get("TERM", "")
    if term in ("", "dumb", "unknown"):
        return f"TERM={term or '(unset)'} is not a terminal the Settings TUI can drive"
    try:
        curses.setupterm(term, sys.stdout.fileno())
    except curses.error as exc:
        return f"TERM={term} is not a terminal the Settings TUI can drive ({exc})"
    if not curses.tigetstr("cup"):
        return f"TERM={term} cannot place the cursor, so the Settings TUI cannot run in it"
    return None


# ---- the effect runner (one worker thread) ----------------------------------------------
class Runner:
    """Runs Fetch/Post effects on one daemon worker thread, answers on a queue.

    `live` is the set of request ids the reducer still waits for; the main thread replaces it
    (one reference assignment) after every event, and the worker skips anything not in it.
    """

    def __init__(self, client: sc.Client) -> None:
        self.client = client
        self.todo: queue.Queue[tm.Fetch | tm.Post] = queue.Queue()
        self.done: queue.Queue[tm.Result] = queue.Queue()
        self.live: frozenset[int] = frozenset()
        threading.Thread(target=self._work, name="settings-tui-worker", daemon=True).start()

    def submit(self, effect: tm.Fetch | tm.Post) -> None:
        """Queue one request for the worker."""
        self.todo.put(effect)

    def answers(self) -> list[tm.Result]:
        """Every answer that has arrived, without waiting."""
        out = []
        while True:
            try:
                out.append(self.done.get_nowait())
            except queue.Empty:
                return out

    def _work(self) -> None:
        while True:
            e = self.todo.get()
            if e.rid not in self.live:
                continue                       # superseded before it was sent
            self.done.put(tm.Result(e.rid, self._run(e)))

    def _run(self, e: tm.Fetch | tm.Post) -> sc.Result:
        try:
            if isinstance(e, tm.Post):
                return self.client.post(e.path, e.body)
            return self.client.get(e.path)
        except Exception as exc:  # noqa: BLE001 - thread boundary: the UI must get an answer
            return sc.Result(ok=False, status=None, data={},
                             error=f"the request failed: {exc!r}", down=False)


# ---- the terminal ---------------------------------------------------------------------------
class Screen:
    """The curses screen: keys in, frames out. Main thread only."""

    def __init__(self, scr: Any) -> None:
        self.scr = scr
        self.keys = _curses_keys()
        self.kind: tuple | None = None
        self.last: tm.State | None = None
        scr.keypad(True)
        scr.timeout(KEY_TIMEOUT_MS)
        self._cursor(False)

    def size(self) -> tuple[int, int]:
        """(rows, cols) of the terminal now."""
        return self.scr.getmaxyx()

    def _cursor(self, on: bool) -> None:
        try:
            curses.curs_set(1 if on else 0)
        except curses.error:
            pass                               # a terminal without cursor visibility control

    def read(self) -> list[tm.Event]:
        """The events for whatever arrived within one key timeout (maybe none)."""
        try:
            ch = self.scr.get_wch()
        except curses.error:
            return []
        if ch == curses.KEY_RESIZE:
            return [tm.Resize(*self.size())]
        if isinstance(ch, int):
            name = self.keys.get(ch)
            return [tm.Key(name)] if name else []
        return [tm.Key(k) for k in tm.normalise(self._burst(ch))]

    def _burst(self, first: str) -> str:
        """`first`, plus the rest of an escape sequence curses did not recognise."""
        if first != "\x1b":
            return first
        raw = [first]
        self.scr.timeout(0)
        try:
            for _ in range(ESC_BURST_MAX):
                nxt = self.scr.get_wch()
                if not isinstance(nxt, str):       # KEY_RESIZE or a known key: read it next
                    curses.ungetch(nxt)
                    break
                raw.append(nxt)
        except curses.error:
            pass
        finally:
            self.scr.timeout(KEY_TIMEOUT_MS)
        return "".join(raw)

    def draw(self, s: tm.State, force: bool = False) -> tv.Frame | None:
        """Draw `s`'s frame; the frame (None when a fault was drawn instead)."""
        kind = (s.tab, s.overlay.kind if s.overlay else None, s.rows, s.cols,
                bool(s.sources[tm.active_source(s)].down))
        if force or kind != self.kind:
            self.scr.clear()                   # a full repaint: the credit is resent with it
            self.kind = kind
        try:
            f = tv.frame(s)
            lines = f.lines
        except Exception as exc:  # noqa: BLE001 - the UI boundary: never lose the screen
            f, lines = None, tv.error_frame(s.rows, s.cols, repr(exc))
        self._blit(lines, f)
        return f

    def _blit(self, lines: list[str], f: tv.Frame | None) -> None:
        self.scr.erase()
        for y, line in enumerate(lines):
            try:
                self.scr.addstr(y, 0, line)
            except curses.error:
                pass                           # the bottom-right cell cannot advance the cursor
        try:
            for y, x0, x1 in (f.highlights if f else ()):
                self.scr.chgat(y, x0, max(0, x1 - x0), curses.A_REVERSE)
            if f and f.cursor:
                self.scr.move(*f.cursor)
        except curses.error:
            pass                               # a frame for a size the terminal just left
        self._cursor(bool(f and f.cursor))
        self.scr.refresh()


def _viewport(s: tm.State, f: tv.Frame | None) -> list[tm.Event]:
    """The Viewport report when the frame's scroll differs from what the state knows."""
    tab = tm.TAB_IDS[s.tab]
    if f is None or (s.scroll.get(tab), s.max_scroll.get(tab)) == (f.offset, f.max_offset):
        return []
    return [tm.Viewport(tab, f.offset, f.max_offset)]


def _step(s: tm.State, ev: tm.Event) -> tuple[tm.State, list[tm.Effect]]:
    """tm.reduce, with a fault in it shown on the hint line instead of ending the TUI."""
    try:
        return tm.reduce(s, ev)
    except Exception as exc:  # noqa: BLE001 - the UI boundary: keep the last good state
        s = copy.deepcopy(s)
        s.flash = f"internal error, event ignored: {exc!r}"
        if isinstance(ev, tm.Result):          # never wait for an answer that faulted
            s.pending.pop(ev.rid, None)
            for src in s.sources.values():
                if src.rid == ev.rid:
                    src.rid, src.error = None, s.flash
            b = s.buffer
            if b is not None and ev.rid in (b.save_rid, b.test_rid):
                b.save_rid = None if b.save_rid == ev.rid else b.save_rid
                b.test_rid = None if b.test_rid == ev.rid else b.test_rid
        return s, []


def run(scr: Any, panel: str | None, client: sc.Client, ascii_only: bool) -> int:
    """The draw loop; returns the exit code when the reducer asks to quit."""
    screen = Screen(scr)
    rows, cols = screen.size()
    s, effects = tm.init(panel, rows, cols, now=time.monotonic(), ascii_only=ascii_only)
    runner = Runner(client)
    force = False
    while True:
        runner.live = frozenset(s.pending)
        for e in effects:
            if isinstance(e, tm.Quit):
                return 0
            if isinstance(e, tm.Redraw):
                force = True
            else:
                runner.submit(e)
        f = screen.draw(s, force)
        force, effects = False, []
        resized = [tm.Resize(*screen.size())] if screen.size() != (s.rows, s.cols) else []
        events = resized + _viewport(s, f) + screen.read() + runner.answers()
        for ev in events + [tm.Tick(time.monotonic())]:
            s, more = _step(s, ev)
            effects += more


class _Parser(argparse.ArgumentParser):
    """argparse whose usage errors are refusals like the others: with the credit, exit 2."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        sys.exit(_refuse(message))


def _parser() -> argparse.ArgumentParser:
    p = _Parser(
        prog="igorlmctl tui",
        description="IgorLM Settings in a terminal: the Models, Model catalog, LM Studio and "
                    "About tabs of the daemon on this host, for servers reached over SSH. "
                    + CREDIT + ".",
        epilog=f"Keys: ? or h shows them all. {alternative()} {CREDIT}")
    p.add_argument("panel", nargs="?", metavar="panel",
                   help="the tab to open: " + ", ".join(ms.TUI_PANELS))
    return p


def panel_problem(panel: str | None) -> str | None:
    """Why the TUI cannot open `panel`, or None: a dashboard-only tab names the dashboard
    command (feature_dashboard T-29), any other unknown one lists the TUI's tabs."""
    if panel is None or panel in ms.TUI_PANELS:
        return None
    if panel in ms.SETTINGS_PANELS:
        return f"{panel} is on the dashboard only (igorlmctl dashboard {panel})"
    return f"no Settings panel {panel!r}: one of {', '.join(ms.TUI_PANELS)}"


def _set_locale() -> None:
    """The user's locale for curses' wide-character output; one this host lacks (an SSH
    client forwards LANG and LC_*) falls back to C.UTF-8, then C, never a traceback."""
    for name in ("", "C.UTF-8", "C"):
        try:
            locale.setlocale(locale.LC_ALL, name)
            return
        except locale.Error:
            continue


def _ascii_only() -> bool:
    """True when the terminal's encoding is not UTF-8 (non-ASCII is then drawn as "?")."""
    return locale.getpreferredencoding(False).upper().replace("-", "") != "UTF8"


def main(argv: list[str] | None = None) -> int:
    """`igorlmctl tui [panel]`: the exit code (0 on quit, 2 when refused)."""
    args = _parser().parse_args(argv)
    why = panel_problem(args.panel)
    if why:
        return _refuse(why)
    _set_locale()
    why = terminal_problem()
    if why:
        return _refuse(why)
    os.environ.setdefault("ESCDELAY", str(ESC_DELAY_MS))
    for pinned in ("LINES", "COLUMNS"):        # exported, they freeze ncurses' size: a resize
        os.environ.pop(pinned, None)           # would then never reach the frame (the credit)
    try:
        return curses.wrapper(run, args.panel, sc.Client(), _ascii_only())
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    except Exception as exc:  # noqa: BLE001 - the terminal is restored; keep the credit
        if os.environ.get("IGORLM_DEBUG"):
            raise
        print(f"igorlmctl tui: internal error: {exc!r}\n{CREDIT}", file=sys.stderr)
        return EXIT_FAULT


if __name__ == "__main__":
    sys.exit(main())
