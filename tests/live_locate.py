#!/usr/bin/env python3
"""IT-A1 (feature_igorlm_share_boost): `locate` end to end against the REAL stack — the
fast model behind the balancer (:1235) — on questions about THIS repository, each with a
known answer: a definition's line found mechanically (the anchor). A question counts as
correct when one returned range holds its anchor.

Deliberately NOT named test_*.py: run-tests.sh stays hermetic. It calls the worktree's own
server.locate in-process; the ledger and the gate journal go to a throwaway directory, never
~/.local/state/igorlm. It refuses to run unless the balancer's /status answers, so it never
triggers the daemon's stack self-healing.

Run: .venv/bin/python tests/live_locate.py [N]   (the first N questions; default all)
"""
import json
import os
import re
import sys
import tempfile
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from igorlm import answer_signals as sig  # noqa: E402
from igorlm import server  # noqa: E402

_STATE = tempfile.mkdtemp(prefix="igorlm-live-locate-")
server.LEDGER_DIR = _STATE
server.LEDGER = os.path.join(_STATE, "ledger.jsonl")
RANGE_RE = re.compile(r"^(/\S+):(\d+)-(\d+)  ")

# (question, files, anchor file, anchor regex): the anchor is the line the answer must hold.
QUESTIONS = [
    ("Where is the function that decides whether a view of a file is denied or allowed?",
     ["igorlm/view_policy.py"], "igorlm/view_policy.py", r"^def decide\("),
    ("Where is the log file rotated to .1 under a lock?",
     ["igorlm/briefing_log.py"], "igorlm/briefing_log.py", r"^def _rotate\("),
    ("Where does a tracked call write its one ledger row and append the footer?",
     ["igorlm/server.py"], "igorlm/server.py", r"^def _finish_call\("),
    ("Where are overlapping or adjacent ranges of one file merged?",
     ["igorlm/locate.py"], "igorlm/locate.py", r"^def _merge\("),
    ("Where is the list of hooks the installer registers in settings.json?",
     ["lib/hooks.sh"], "lib/hooks.sh", r"^hooks_table\(\)"),
]


def _anchor(rel, pattern):
    with open(os.path.join(REPO, rel)) as f:
        return next(i for i, line in enumerate(f, 1) if re.search(pattern, line))


def _lines(path):
    with open(path, "rb") as f:
        return f.read().count(b"\n") + 1


def _balancer_up():
    try:
        with urllib.request.urlopen("http://127.0.0.1:1235/status", timeout=2) as r:
            return bool(json.load(r).get("backends"))
    except (OSError, ValueError):
        return False


def run_one(question, files, anchor_rel, pattern):
    paths = [os.path.join(REPO, f) for f in files]
    anchor = (os.path.join(REPO, anchor_rel), _anchor(anchor_rel, pattern))
    t0 = time.monotonic()
    out = server.locate(paths=paths, question=question)
    took = time.monotonic() - t0
    body = sig.strip_footer(out)
    ranges = [(m.group(1), int(m.group(2)), int(m.group(3)))
              for m in map(RANGE_RE.match, body.split("\n")) if m]
    dropped = re.search(r"(\d+) cited ranges? dropped", body)
    in_bounds = all(os.path.isfile(p) and 1 <= a <= b <= _lines(p) for p, a, b in ranges)
    hit = any(p == anchor[0] and a <= anchor[1] <= b for p, a, b in ranges)
    return {"q": question[:60], "s": round(took, 1), "hits": len(ranges),
            "dropped": int(dropped.group(1)) if dropped else 0, "in_bounds": in_bounds,
            "correct": hit, "tokens": len(body) // 4, "error": body.startswith("IGORLM ERROR"),
            "body": body}


def main():
    if not _balancer_up():
        print("SKIP: the balancer's /status does not answer; nothing was called")
        return 1
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(QUESTIONS)
    results = [run_one(*q) for q in QUESTIONS[:n]]
    for r in results:
        print(json.dumps({k: v for k, v in r.items() if k != "body"}))
        print("   " + r["body"].replace("\n", "\n   "))
    times = sorted(r["s"] for r in results)
    print(f"correct {sum(r['correct'] for r in results)}/{len(results)} · p50 "
          f"{times[len(times) // 2]} s · max {times[-1]} s · every range in bounds: "
          f"{all(r['in_bounds'] for r in results)} · dropped {sum(r['dropped'] for r in results)}")
    with open(server.LEDGER) as f:
        print(f"ledger rows (temp): {sum(1 for _ in f)} in {_STATE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
