"""
`igorlmctl catalog`: the Model catalog and its install job from a terminal
(feature_lmstudio_model_catalog FR-13; Phase 3 slice 3a: Task 3.5's job half).

  igorlmctl catalog [list]        every entry this machine shows: its state and its Install
                                    (or Verify) with the reason when it is disabled
  igorlmctl catalog status        the install job, or "no install job"; a verified job with
                                    a projector LM Studio placed beside the model reads
                                    "verified, projector beside: <why it is not loaded>"
  igorlmctl catalog install <id>  start the job (download through LM Studio if needed, then
                                    verify the sha256); it never loads the model
  igorlmctl catalog install <id> --screening
                                    the same job for an entry that has no passing test
                                    record for this machine yet (a candidate, or an approved
                                    entry on a system it has not passed on), so `igorlmctl bench
                                    --profile <id>` can measure it: needs the
                                    catalog-candidates Setting on; the copy is never offered
                                    for the model list or Load now
  igorlmctl catalog dismiss       clear a finished job
  igorlmctl catalog stop          stop watching a download (LM Studio keeps downloading)
  igorlmctl catalog load          "Load now": ask the healer to load the listed catalog
                                    autoload model that is not loaded (slice 3b)

Every verb goes through the daemon's own Settings API with settings_client.Client: it reads
the per-process token from GET /settings like any loopback client, and POSTs with the
page's own Origin, so the unchanged guard applies and no CLI-only route exists (T-29). There
is no "add" verb: adding (and so loading) stays a reviewed save in the page.

Exit status: 0 done, 1 refused or the daemon is not running, 2 a usage error. Stdlib only.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping

from igorlm import catalog
from igorlm import settings_client

CATALOG = "/settings/api/catalog"
INSTALL, DISMISS, STOP, LOAD = (CATALOG + "/install", CATALOG + "/dismiss", CATALOG + "/stop",
                               CATALOG + "/load")
_GB = 1000 ** 3


def _gb(n: float | None) -> str:
    return f"{(n or 0) / _GB:.1f} GB"


def describe_job(job: Mapping | None) -> str:
    """One line for the install job (the page's card says the same)."""
    if not job:
        return "no install job"
    state, total = job.get("state"), job.get("bytes_total")
    projector = job.get("projector") if state == "verified" else None
    # bug_mmproj_beside_chat_entry OD-3: a verified job with a projector beside the model reads
    # as the install state, and its reason ends the line.
    line = f"{job.get('entry')}: {catalog.PROJECTOR_BESIDE if projector else state}"
    if state == "downloading":
        line += f", {_gb(job.get('bytes_done'))} of {_gb(total)}"
        if job.get("lm_status"):
            line += f" (LM Studio says: {job['lm_status']})"
    elif state == "verifying":
        line += f", {_gb(job.get('bytes_hashed'))} of {_gb(total)} checked"
    if job.get("screening"):
        line += " (screening copy: for bench --profile only)"
    if job.get("resuming"):
        line += " (resuming)"
    if job.get("step_detail"):
        line += f"; {job['step_detail']}"
    if job.get("error"):
        line += f": {job['error']}"
    if projector:
        line += f": {projector}"
    return line


def _entry_line(card: Mapping) -> str:
    inst = card.get("install") or {}
    action = inst.get("label") or "Install"
    verdict = "available" if inst.get("enabled") else f"not available: {inst.get('reason')}"
    state = card.get("state") or {}
    line = f"{card.get('id')}  [{state.get('state')}]  {action} {verdict}"
    line += "  (downloaded for screening: bench --profile only)" if card.get("screening") else ""
    if state.get("state") == catalog.PROJECTOR_BESIDE and state.get("projector_reason"):
        line += f"; not loaded: {state['projector_reason']}"     # OD-3: why Add/Load are off
    return line


def _down(result: settings_client.Result) -> int:
    print(f"igorlmctl catalog: the daemon is not running ({result.error})", file=sys.stderr)
    return 1


def _refused(result: settings_client.Result) -> int:
    print(f"igorlmctl catalog: {result.error}", file=sys.stderr)
    return 1


def cmd_list(client: settings_client.Client) -> int:
    r = client.get(CATALOG)
    if r.down:
        return _down(r)
    if not r.ok:
        return _refused(r)
    for problem in (r.data.get("catalog") or {}).get("problems") or ():
        print(f"catalog problem: {problem}")
    for card in r.data.get("entries") or ():
        print(_entry_line(card))
    actions = r.data.get("actions") or {}
    if not actions.get("ok"):
        print(f"view only: {actions.get('reason')}")
    print(f"job: {describe_job(r.data.get('job'))}")
    return 0


def cmd_status(client: settings_client.Client) -> int:
    r = client.get(CATALOG)
    if r.down:
        return _down(r)
    if not r.ok:
        return _refused(r)
    print(describe_job(r.data.get("job")))
    return 0


def _post(client: settings_client.Client, path: str, body: dict, done: str) -> int:
    r = client.post(path, body)
    if r.down:
        return _down(r)
    if not r.ok:
        return _refused(r)
    print(done)
    print(describe_job(r.data.get("job")))
    return 0


def _load_now(client: settings_client.Client) -> int:
    """POST Load now: the healer starts (or follows the running repair) and loads it."""
    r = client.post(LOAD, {})
    if r.down:
        return _down(r)
    if not r.ok:
        return _refused(r)
    kick = r.data.get("kick")
    print("loading now: follow it in Settings → Model catalog" if kick == "started"
          else "loads after the current repair: follow it in Settings → Model catalog")
    return 0


def install_body(entry: str, screening: bool) -> dict:
    """The install route's body: {"entry"}, plus "screening": true for a screening install."""
    return {"entry": entry, "screening": True} if screening else {"entry": entry}


def parser() -> argparse.ArgumentParser:
    """The `igorlmctl catalog` argument parser."""
    ap = argparse.ArgumentParser(prog="igorlmctl catalog",
                                 description="The Model catalog and its install job.")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list", help="every entry, its state and its Install")
    sub.add_parser("status", help="the install job")
    install = sub.add_parser("install", help="download (if needed) and verify an entry")
    install.add_argument("entry", help="the catalog entry id (igorlmctl catalog list)")
    install.add_argument("--screening", action="store_true",
                         help="download and verify an entry with no test record for this "
                              "machine (a candidate, or an approved entry on a system it "
                              "has not passed on yet), only for igorlmctl bench --profile "
                              "(needs the "
                              "catalog-candidates Setting on); never added to the list or "
                              "loaded")
    sub.add_parser("dismiss", help="clear a finished job")
    sub.add_parser("stop", help="stop watching a download; LM Studio keeps downloading")
    sub.add_parser("load", help="Load now: the healer loads the listed catalog model")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    client = settings_client.Client()
    if a.cmd in (None, "list"):
        return cmd_list(client)
    if a.cmd == "status":
        return cmd_status(client)
    if a.cmd == "install":
        return _post(client, INSTALL, install_body(a.entry, a.screening),
                     "started: follow it with igorlmctl catalog status")
    if a.cmd == "dismiss":
        return _post(client, DISMISS, {}, "dismissed")
    if a.cmd == "load":
        return _load_now(client)
    return _post(client, STOP, {}, "stopped watching; LM Studio keeps downloading")


if __name__ == "__main__":
    from igorlm.hostos import terminal as hostterminal
    hostterminal.utf8_streams()
    sys.exit(main())
