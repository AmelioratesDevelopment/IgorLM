"""`python -m igorlm.release`: the release client's command line (feature_release_updates
FR-5..FR-10, FR-14, FR-15; Tasks 2.9, 3.1, 3.5). bin/igorlmctl dispatches here on a release
install (and for `migrate` on a checkout); the cross-platform `ctl` (Phase 4) will too.

    check                          current <v> | available <v> | refused <why> | failed
    update                         check, stage, build, activate; rolled back on failure
    rollback [--restore-state]     back to the kept previous version (no download)
    status                         version, previous, channel, token (set, built in, not
                                   set, or not used for a public github channel), last check
    config [--channel C] [--url U] [--source forgejo|static|github] [--token-stdin]
           [--clear-token]
    repair                         finish or undo an interrupted switch
    adopt DIR                      first install: DIR (an extracted release) becomes
                                   <app>/versions/<v> and <app>/current (install.sh runs it)
    migrate --to-release --from CHECKOUT [--channel C] [--url U] [--source S] --yes
                                   a git install becomes a release install (FR-15)
    migrate --to-git CHECKOUT --yes
                                   and back: the registrations move to the checkout again

Exit codes: 0 done (also "current" and "available"), 1 failed, 2 refused (the codes
update_job already reads). The token is read from stdin only, and is never printed. `adopt`
needs only the standard library (the system python runs it before any venv exists); every other
command imports the release client, which needs `cryptography` (the venv has it).
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import TYPE_CHECKING, TextIO

from igorlm import update_result as ur
from igorlm.release.channel import SOURCES
from igorlm.release.layout import LayoutError

if TYPE_CHECKING:
    from igorlm.release import updater

# migrate.MigrateError reasons that are refusals (nothing changed), not failures.
ADOPT_REFUSALS = frozenset({"installed", "not-a-release", "inside", "link"})


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m igorlm.release",
                                description="IgorLM signed release updates.")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="ask the channel whether a newer version is available")
    sub.add_parser("update", help="install the channel's newer version, if any")
    rb = sub.add_parser("rollback", help="go back to the kept previous version")
    rb.add_argument("--restore-state", action="store_true",
                    help="also put back the settings saved before the update (needed across a "
                         "state format change; changes made since are lost)")
    sub.add_parser("status", help="show the install's version and channel")
    cf = sub.add_parser("config", help="change the channel or the token")
    cf.add_argument("--channel", help="the channel to follow (pilot, stable)")
    cf.add_argument("--url", help="the channel's URL")
    cf.add_argument("--source", choices=SOURCES, help="how the channel's head is found")
    cf.add_argument("--token-stdin", action="store_true", help="read the token from stdin")
    cf.add_argument("--clear-token", action="store_true",
                    help="forget the stored token (a token built into the release stays)")
    sub.add_parser("repair", help="finish or undo an interrupted switch")
    ad = sub.add_parser("adopt", help="install an extracted release as the first version")
    ad.add_argument("directory", help="the extracted release (the folder with RELEASE.json)")
    mg = sub.add_parser("migrate", help="move this host between a git checkout and a release")
    way = mg.add_mutually_exclusive_group(required=True)
    way.add_argument("--to-release", action="store_true",
                     help="install the channel's release and move to it (needs --from)")
    way.add_argument("--to-git", metavar="CHECKOUT", help="move back to this git checkout")
    mg.add_argument("--from", dest="checkout", metavar="CHECKOUT",
                    help="the git checkout this host runs now")
    mg.add_argument("--channel", help="the channel to follow (default: the checkout's pilot)")
    mg.add_argument("--url", help="the channel's URL")
    mg.add_argument("--source", choices=SOURCES, help="how the channel's head is found")
    mg.add_argument("--yes", action="store_true", help="confirm (igorlmctl asks y/N first)")
    return p


def _adopt(directory: str) -> int:
    """`adopt DIR` with the standard library only (module docstring)."""
    from igorlm.release import layout, migrate
    try:
        lay = layout.Layout(layout.app_root())
        got = migrate.adopt(os.path.abspath(directory), lay)
    except migrate.MigrateError as e:
        if e.reason in ADOPT_REFUSALS:
            print(ur.refused(f"{e.reason}: {e}"))
            return ur.EXIT_REFUSED
        print(ur.failed(str(e)))
        return ur.EXIT_FAILED
    except (OSError, LayoutError) as e:
        print(ur.failed(f"{type(e).__name__}: {e}"))
        return ur.EXIT_FAILED
    print(ur.step(f"{'adopted' if got.adopted else 'already installed:'} {got.version}"))
    return ur.EXIT_OK


def _migrate(args: argparse.Namespace, ctx: updater.Context) -> int:
    from igorlm.release import updater
    if args.to_git:
        return updater.do_migrate_to_git(ctx, args.to_git, confirmed=args.yes)
    if not args.checkout:
        print(ur.refused("migrate --to-release needs --from <the git checkout>"))
        return ur.EXIT_REFUSED
    return updater.do_migrate(ctx, updater.MigrateRequest(
        checkout=args.checkout, channel=args.channel, url=args.url, source=args.source,
        confirmed=args.yes))


def _dispatch(args: argparse.Namespace, ctx: updater.Context, stdin: TextIO) -> int:
    from igorlm.release import updater
    if args.command == "check":
        return updater.do_check(ctx)
    if args.command == "update":
        return updater.do_update(ctx)
    if args.command == "rollback":
        return updater.do_rollback(ctx, restore=args.restore_state)
    if args.command == "status":
        return updater.do_status(ctx)
    if args.command == "repair":
        return updater.do_repair(ctx)
    if args.command == "migrate":
        return _migrate(args, ctx)
    token = stdin.readline().strip() if args.token_stdin else None
    return updater.do_config(ctx, channel=args.channel, url=args.url, source=args.source,
                             token=token, clear_token=args.clear_token)


def _plain_output() -> None:
    """stdout and stderr as `igorlmctl` writes them (igorlm/ctl.py _plain_output), since both
    updaters' lines go to the same update.log and are read back as UTF-8: UTF-8 whatever the
    locale, and "\\n" line ends. A detached update runs this file with `python -I`, which
    ignores PYTHONUTF8, so on Windows its output was in the console's code page: an
    installer's failure text (it holds a ✗) or a path outside that code page then ended the
    run with UnicodeEncodeError on the very line that says how it ended. A stream that
    cannot be reconfigured (a test's StringIO) is left alone."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace", newline="\n")
        except (AttributeError, ValueError):
            pass


def main(argv: list[str], ctx: updater.Context | None = None,
         stdin: TextIO | None = None) -> int:
    """Run one command; `ctx` defaults to this host's (updater.default_context)."""
    _plain_output()
    args = _parser().parse_args(argv)
    if args.command == "adopt":
        return _adopt(args.directory)
    from igorlm.release import updater
    try:
        context = ctx if ctx is not None else updater.default_context()
    except LayoutError as e:
        print(ur.failed(str(e)))
        return ur.EXIT_FAILED
    return _dispatch(args, context, stdin if stdin is not None else sys.stdin)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
