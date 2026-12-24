"""The setup checklist's fixes, judged with the fix table whose every row is shown (not a
suite: shared by tests/test_setup_actions.py and tests/test_setup_api.py).

A Panel judges its facts with the fix table of the system it runs on (igorlm/setup_fixes.py).
Linux's table has every row. Windows' still holds drafts, rows whose instruction nobody has
followed on a real Windows machine yet, and a draft is never shown: a check that fails there
says so and offers no fix, and an action a draft row would offer cannot be confirmed
("not-offered"). What these suites pin about a fix is code both systems run (which row an
engine's failure picks, what an action says it will run, when a confirmation is refused, what
the journal keeps), so they judge the Panel's OWN facts a second time with Linux's table,
which is tests/test_setup_check.py's rule (_panel_setup), and check on the way that the
system's own judgement says the same and only leaves fixes out:

    every_fix(panel, native)   `native` (a checklist `panel` has just judged) judged again
                               with every fix row shown
    EveryFix(panel)            the Panel as setup_actions.run() and a Settings handler ask
                               it: fresh_checklist() is every_fix() of the Panel's own
    shows(native, check_id)    whether this system's own table shows a fix row for the check
                               (False for a draft): what a case asks before it says what the
                               system's own judgement offers

MOCKING (RULE 5): none. The Panel, its facts, setup_check.evaluate() and both fix tables are
the real ones; the only choice made here is which of the two real tables is read.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from igorlm import catalog  # noqa: E402
from igorlm import catalog_panel as cp  # noqa: E402
from igorlm import setup_check as sc  # noqa: E402
from igorlm import setup_fixes as fx  # noqa: E402

EVERY_ROW = "Linux"                     # the table whose every row is verified


def _plain(value):
    return json.loads(json.dumps(value))


def _told(result):
    return [(c["id"], c["status"], c["detail"]) for c in result["checks"]]


def every_fix(panel, native):
    """The facts `native` was judged from, judged with EVERY_ROW's table. `native` must be a
    checklist `panel` judged just now (its facts are read again from the Panel's own cache).
    Asserted: both say the same about every check (the judges do not depend on the system),
    a fix this system shows is the same kind of fix there, and on the system that IS
    EVERY_ROW the two are one and the same checklist."""
    result = sc.evaluate(cp.setup_input(panel.facts(), catalog.load()[0]), EVERY_ROW)
    assert _told(result) == _told(native), "the judges do not depend on the system"
    by = {c["id"]: c for c in result["checks"]}
    for check in native["checks"]:
        fix, shown = check["fix"], by[check["id"]]["fix"]
        assert fix is None or (shown is not None and shown["kind"] == fix["kind"]), \
            (check["id"], fix, shown)
    if native["system"] == EVERY_ROW:       # as JSON: `native` may have come over HTTP
        assert _plain(native["checks"]) == _plain(result["checks"]), "one table, one checklist"
    return result


def shows(native, check_id, variant=None):
    """Whether the fix table of the system `native` was judged on shows a row for `check_id`
    (under `variant`, where the check picks one): False for a draft."""
    return fx.fix_for(native["system"], check_id, variant) is not None


class EveryFix:
    """A Panel whose fresh_checklist() is judged with every fix row shown (every_fix): what
    setup_actions.run() and settings_page.Settings.act() are given, so a confirmed action
    runs through the real runner on a system whose own row for it is still a draft. Every
    other attribute is the Panel's own."""

    def __init__(self, panel):
        self.panel = panel

    def fresh_checklist(self, write=True):
        return every_fix(self.panel, self.panel.fresh_checklist(write))

    def __getattr__(self, name):
        return getattr(self.panel, name)
