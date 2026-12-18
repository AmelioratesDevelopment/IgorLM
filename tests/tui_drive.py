"""Drive the Settings TUI's pure reducer in tests (feature_settings_tui): events in, effects out.

No stand-ins: the reducer is a plain function and its API results are settings_client.Result
values built from the real-daemon fixtures in tests/fixtures/tui. Stdlib only.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import settings_client as sc  # noqa: E402
from igorlm import tui_model as tm  # noqa: E402

DOWN_MESSAGE = "IgorLM is not answering on 127.0.0.1:1 (Connection refused)"


def ok(data, status=200):
    return sc.Result(200 <= status < 300, status, data, "" if status < 300 else
                     str(data.get("error") or f"HTTP {status}"), False)


def down(message=DOWN_MESSAGE):
    return sc.Result(False, None, {}, message, True)


def feed(state, *events):
    """(state, every effect) after the events, in order."""
    effects = []
    for ev in events:
        state, out = tm.reduce(state, ev)
        effects.extend(out)
    return state, effects


def keys(state, *names):
    return feed(state, *(tm.Key(n) for n in names))


def requests(effects):
    return [e for e in effects if isinstance(e, (tm.Fetch, tm.Post))]


def answer(state, effects, result_for):
    """Answer every Fetch/Post in `effects` with result_for(effect); the state and the new
    effects those answers caused."""
    out = []
    for e in requests(effects):
        state, more = tm.reduce(state, tm.Result(e.rid, result_for(e)))
        out.extend(more)
    return state, out


def loaded(panel, state_doc=None, catalog_doc=None, rows=24, cols=80, ascii_only=False):
    """A state opened on `panel` with its source answered from the fixtures."""
    s, eff = tm.init(panel, rows=rows, cols=cols, now=0.0, ascii_only=ascii_only)

    def result_for(e):
        return ok(state_doc if e.path == "/settings/api/state" else catalog_doc)
    s, _ = answer(s, eff, result_for)
    return s


def downed(panel, rows=24, cols=80):
    s, eff = tm.init(panel, rows=rows, cols=cols, now=0.0)
    s, _ = answer(s, eff, lambda e: down())
    return s
