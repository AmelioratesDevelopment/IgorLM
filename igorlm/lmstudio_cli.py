"""`igorlmctl lmstudio role|keeper|hold|release|window` (feature_shared_lmstudio_keeper Tasks 3.6
and 6.2).

    igorlmctl lmstudio role [--url URL]   the LM Studio role this host has, or the role a
                                            URL would get (a dry hand-off check: read-only,
                                            no daemon needed)
    igorlmctl lmstudio keeper [status]    the model keeper's state and the exact load it
                                            would run (asks the daemon)
    igorlmctl lmstudio keeper --now       let one load through the keeper's backoff and
                                            hourly cap, and check now
    igorlmctl lmstudio hold --for DUR [--reason TEXT]
                                            hold LM Studio: IgorLM loads no model and the
                                            keeper stands down until DUR passes (90m, 2h,
                                            1h30m, 45s or seconds) or `release`; the no-sudo
                                            way to free the GPU for a game
    igorlmctl lmstudio release            end the user hold
    igorlmctl lmstudio window --for DUR [--at HH:MM] --reason TEXT
                                            open a maintenance window (at most 12 h, starting
                                            now or at the next HH:MM, at most 24 h ahead): a
                                            bench session, Free until needed or a management
                                            job may then unload a protected model. It starts
                                            and stops nothing itself
    igorlmctl lmstudio window --close     close it
    igorlmctl lmstudio window             the window's status

Exit codes: 0 done, 1 refused or IgorLM is not answering, 2 usage. Stdlib only (igorlmctl
runs it on the system python3); it never runs `lms` or systemctl.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections.abc import Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from igorlm import keeper  # noqa: E402
from igorlm import lmstudio  # noqa: E402
from igorlm import lmstudio_owner  # noqa: E402
from igorlm import settings_client  # noqa: E402

PROG = "igorlmctl lmstudio"
ROUTE = "/settings/api/lmstudio/keeper"
_DURATION = re.compile(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?")
_CLOCK = re.compile(r"([01]?\d|2[0-3]):([0-5]\d)")
WINDOW_LABEL = "window     :"


def parse_duration(text: str) -> int:
    """Seconds in "90m", "2h", "1h30m", "45s" or a bare number of seconds.

    Raises:
        ValueError: anything else, or zero.
    """
    text = (text or "").strip()
    if text.isdigit():
        seconds = int(text)
    else:
        m = _DURATION.fullmatch(text)
        if not text or m is None or not any(m.groups()):
            raise ValueError(f"not a duration: {text!r} (use 90m, 2h, 1h30m, 45s or seconds)")
        h, mins, s = (int(g or 0) for g in m.groups())
        seconds = h * 3600 + mins * 60 + s
    if seconds <= 0:
        raise ValueError("a duration must be above zero")
    return seconds


def at_epoch(text: str, now: float) -> float:
    """The epoch of the next local HH:MM at or after `now`'s minute: today, or tomorrow once
    it has passed (so it is never more than 24 h ahead).

    Raises:
        ValueError: not an HH:MM clock time.
    """
    m = _CLOCK.fullmatch((text or "").strip())
    if m is None:
        raise ValueError(f"not a clock time: {text!r} (use HH:MM, 24-hour)")
    t = time.localtime(now)
    for day in (0, 1):
        at = time.mktime((t.tm_year, t.tm_mon, t.tm_mday + day, int(m.group(1)),
                          int(m.group(2)), 0, 0, 0, -1))
        if at > now - 60:
            return at
    raise ValueError(f"not a clock time: {text!r}")     # unreachable: tomorrow is ahead


def _detect() -> str | None:
    """The foreign unit LM Studio's running process sits in (lmstudio_owner.detect_owner)."""
    lms_bin = os.environ.get("IGORLM_LMS", os.path.expanduser("~/.lmstudio/bin/lms"))
    home = lmstudio.home(lms_bin)
    insts = lmstudio.installs(home)
    return lmstudio_owner.detect_owner(lmstudio.process_pid(home, insts) if insts else None)


def role_text(url: str | None) -> str:
    """The role line (as doctor prints it) and the keeper's eligibility, for this host's
    engines or, with `url`, for a host whose engine used that URL. Reads backends.toml and
    /proc only."""
    explicit = os.environ.get("IGORLM_LMSTUDIO")
    urls = [url] if url else lmstudio_owner.engine_urls(explicit)
    cfg = lmstudio_owner.read_config()
    r = lmstudio_owner.host_role(lmstudio.applies(urls), cfg, _detect, always_detect=True)
    ok, why = keeper.eligible(r.name, cfg.keeper, cfg.problems)
    lines = lmstudio_owner.doctor_lines(r, cfg) or [lmstudio_owner.role_line(r)]
    lines += [f"keeper: {'on' if ok else 'off'} ({why})"]
    lines += [f"  problem: {p}" for p in cfg.problems]
    return "\n".join(lines)


def _down_text(error: str, where: str) -> str:
    """The down message, naming the address once."""
    return error if where in (error or "") else f"IgorLM is not answering at {where}: {error}"


def _client_reply(result: settings_client.Result, client: settings_client.Client) -> int:
    if result.down:
        print(_down_text(result.error, client.where), file=sys.stderr)
        return 1
    if not result.ok:
        print(result.error or f"HTTP {result.status}", file=sys.stderr)
        return 1
    data = result.data
    for line in data.get("lines") or ():
        print(line)
    if data.get("hold"):
        print(f"hold       : {data['hold']}")
    if data.get("window"):
        print(f"{WINDOW_LABEL} {data['window']}")
    if data.get("text"):
        print(data["text"])
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=PROG, description="LM Studio's role, the model keeper and "
                                                       "the user hold on this machine.")
    sub = p.add_subparsers(dest="verb", required=True)
    role = sub.add_parser("role", help="this host's LM Studio role, or the role a URL would get")
    role.add_argument("--url", help="an engine URL to check (e.g. http://127.0.0.1:1234)")
    kp = sub.add_parser("keeper", help="the model keeper's state")
    kp.add_argument("what", nargs="?", choices=["status"], default="status")
    kp.add_argument("--now", action="store_true",
                    help="let one load through the backoff and the hourly cap, and check now")
    hold = sub.add_parser("hold", help="hold LM Studio: IgorLM loads no model for a while")
    hold.add_argument("--for", dest="duration", required=True, help="90m, 2h, 1h30m, 45s")
    hold.add_argument("--reason", default="", help="why (shown by doctor and to calls)")
    sub.add_parser("release", help="end the user hold")
    win = sub.add_parser("window", help="the maintenance window: protected models may be "
                                        "unloaded by actions you start")
    win.add_argument("--for", dest="duration", help="its length, at most 12h (90m, 2h, 1h30m)")
    win.add_argument("--at", help="start at the next HH:MM (at most 24 h ahead); default now")
    win.add_argument("--reason", default="", help="required: who said OK, and for what")
    win.add_argument("--close", action="store_true", help="close the window")
    return p


def _window_request(args: argparse.Namespace) -> dict | str | None:
    """The POST body of a `window` verb, a usage error's text, or None for the status."""
    if args.close:
        return ("--close takes no --for, --at or --reason"
                if args.duration or args.at or args.reason else {"action": "window-close"})
    if not args.duration:
        return "--at and --reason need --for" if args.at or args.reason else None
    if not args.reason.strip():
        return "a maintenance window needs --reason (who said OK, and for what)"
    try:
        body = {"action": "window", "seconds": parse_duration(args.duration),
                "reason": args.reason}
        if args.at:
            now = time.time()
            at = at_epoch(args.at, now)
            if at > now:                 # this minute is "now": the daemon starts it at once
                body["at"] = at
    except ValueError as e:
        return str(e)
    return body


def _window(args: argparse.Namespace, client: settings_client.Client) -> int:
    request = _window_request(args)
    if isinstance(request, str):
        print(f"{PROG} window: {request}", file=sys.stderr)
        return 2
    if request is not None:
        return _client_reply(client.post(ROUTE, request), client)
    result = client.get(ROUTE)
    if result.down or not result.ok:
        return _client_reply(result, client)
    print(f"{WINDOW_LABEL} {result.data.get('window') or 'none (protected models stay loaded)'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run one `igorlmctl lmstudio` verb; the exit code (see the module docstring)."""
    args = _parser().parse_args(argv)
    if args.verb == "role":
        print(role_text(args.url))
        return 0
    client = settings_client.Client()
    if args.verb == "window":
        return _window(args, client)
    if args.verb == "keeper":
        result = client.post(ROUTE, {"action": "now"}) if args.now else client.get(ROUTE)
        code = _client_reply(result, client)
        return code if not args.now or code else _client_reply(client.get(ROUTE), client)
    if args.verb == "hold":
        try:
            seconds = parse_duration(args.duration)
        except ValueError as e:
            print(f"{PROG} hold: {e}", file=sys.stderr)
            return 2
        return _client_reply(client.post(ROUTE, {"action": "hold", "seconds": seconds,
                                                 "reason": args.reason}), client)
    return _client_reply(client.post(ROUTE, {"action": "release"}), client)


if __name__ == "__main__":
    from igorlm.hostos import terminal as hostterminal
    hostterminal.utf8_streams()
    sys.exit(main())
