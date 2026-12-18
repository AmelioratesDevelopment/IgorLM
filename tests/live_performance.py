#!/usr/bin/env python3
"""L-1 (feature_performance_report): the performance report on THIS machine's real data.

Read-only against the live state. Both live indexes are COPIED to a temp dir and the report
runs on the copies (IGORLM_USAGE_INDEX / IGORLM_EFF_INDEX), reading the real transcripts,
ledger and config. It times a forced full rebuild (`--full --json`), a second run that only
catches up (`--json`) and the page (`--html PATH --no-open`), each in its own child process,
and checks the gates NFR-3 (full <= 90 s, refresh <= 10 s) and NFR-4 (peak RSS <= 512 MB).
The live index files must be sha256-identical before and after.

Not part of run-tests.sh (like the other tests/live_*.py). Run it through
mcp__igorlm__run_and_digest:  python3 tests/live_performance.py [--keep]
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PERF = os.path.join(ROOT, "igorlm", "performance.py")
STATE = os.path.expanduser("~/.local/state/igorlm")
LIVE = {"usage": os.path.join(STATE, "usage-index.json"),
        "effectiveness": os.path.join(STATE, "effectiveness-index.json")}
GATES = {"full_s": 90.0, "refresh_s": 10.0, "peak_mb": 512.0}


def sha256(path):
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except FileNotFoundError:
        return None


def rebuilt_reason(path):
    with open(path) as f:
        return (json.load(f).get("rebuilt") or {}).get("reason")


def run(args, env):
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, PERF, *args], capture_output=True, text=True,
                       env=env, timeout=900)
    secs = round(time.perf_counter() - t0, 2)
    if r.returncode != 0:
        raise SystemExit(f"{args} exited {r.returncode}: {r.stderr[-2000:]}")
    return secs, r


def summary(data):
    h, m, o, c = data["headline"], data["igorlm"], data["overflow"], data["coverage"]

    def val(part, key):
        return None if "error" in part else part[key]["value"]

    mix = o.get("mix") or {}
    return {"window": {k: val(h["window"], k) for k in ("spend", "offset", "share", "calls")},
            "since": dict({k: val(h["since"], k) for k in ("spend", "offset", "share")},
                          label=h["since"].get("label")),
            "savings_all": None if "error" in h["savings"] else
            h["savings"]["all"]["tokens"]["value"],
            "outages": [(o_["start"], o_["calls"], o_["engines"]) for o_ in m.get("outages", [])],
            "overflow": (mix.get("remote"), mix.get("calls"), mix.get("label")) if mix
            else o.get("note"),
            "coverage_from": c["transcripts"].get("coverage_from"),
            "eff_days": (c["eff_index"].get("first_day"), c["eff_index"].get("last_day")),
            "errors": data["errors"]}


def main(argv):
    before = {k: sha256(p) for k, p in LIVE.items()}
    tmp = tempfile.mkdtemp(prefix="igorlm-L1-")
    try:
        copies = {k: os.path.join(tmp, os.path.basename(p)) for k, p in LIVE.items()}
        for k, p in LIVE.items():
            if os.path.exists(p):
                shutil.copy2(p, copies[k])
        env = dict(os.environ, IGORLM_USAGE_INDEX=copies["usage"],
                   IGORLM_EFF_INDEX=copies["effectiveness"])
        full_s, full = run(["--full", "--json"], env)
        refresh_s, again = run(["--json"], env)
        page = os.path.join(tmp, "performance-report.html")
        page_s, _ = run(["--html", page, "--no-open"], env)
        d_full, d_again = json.loads(full.stdout), json.loads(again.stdout)
        out = {"full": {"wall_s": full_s, "run": d_full["run"]},
               "refresh": {"wall_s": refresh_s, "run": d_again["run"]},
               "page": {"wall_s": page_s, "bytes": os.path.getsize(page)},
               "figures": summary(d_again),
               "rebuilt": {k: rebuilt_reason(p) for k, p in copies.items()}}
    finally:
        if "--keep" not in argv:
            shutil.rmtree(tmp, ignore_errors=True)
    after = {k: sha256(p) for k, p in LIVE.items()}
    peak = max(out["full"]["run"]["peak_rss_mb"], out["refresh"]["run"]["peak_rss_mb"])
    out["gates"] = {"full_s <= 90": full_s <= GATES["full_s"],
                    "refresh_s <= 10": refresh_s <= GATES["refresh_s"],
                    "peak_mb <= 512": peak <= GATES["peak_mb"],
                    "live indexes unchanged": before == after}
    out["live_sha256"] = {"before": before, "after": after}
    print(json.dumps(out, indent=1, default=str))
    return 0 if all(out["gates"].values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
