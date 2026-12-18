"""Where Home's update facts and actions come from, by install kind (feature_release_updates
FR-13, FR-5; Task 3.4).

    for_root(root)  None for a git checkout: dashboard_api keeps its git code path exactly as it
                    was (git fetch, pending commits, `igorlmctl update [--stash]`); a
                    ReleaseSource for a release install (<app>/current)

A ReleaseSource answers in the git path's shapes, so Home's card needs only small additions:
its freshness has "behind" 1 while the last check found a newer version and "upstream" "<channel>
channel"; its pending list holds that one version; Check for updates runs the release check in
the daemon (`python -m igorlm.release check`'s code, with its timeouts, recording the answer in
release-state.json); Update and Roll back run the release client on the RESOLVED versions/<v>
interpreter (update_job.release_command). The token route writes <config>/release-token (0600)
and answers only {"token": "set" | "built in" | "not set" | "not used (public channel)"} ("built
in": the running release carries its own read-only token, FR-5; "not used": a github channel is
anonymous, feature_open_source_release FR-2); the token is never returned, logged or printed.

A detached update (a transient unit) does not inherit the daemon's environment: it reads the
token from <config>/release-token or the release's built-in one, never from
IGORLM_RELEASE_TOKEN.
"""
from __future__ import annotations

import calendar
import dataclasses
import os
import time
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from igorlm import update_job
from igorlm import update_result as ur
from igorlm.release import channel as ch
from igorlm.release import layout as lo
from igorlm.release import manifest as mf
from igorlm.release import state, tree

if TYPE_CHECKING:
    from igorlm.release.updater import Context

CHANNELS = ("pilot", "stable")
COMMIT_LEN = 7
Reply = tuple[int, dict]


def for_root(root: str, context: Callable[[], Context] | None = None) -> ReleaseSource | None:
    """A ReleaseSource when `root` is a release install, else None (a checkout, or a tree the
    install-kind rule refuses: the git path then answers as it always did)."""
    try:
        kind = lo.install_kind(root)
    except lo.LayoutError:
        return None
    return ReleaseSource(root, context) if kind == lo.RELEASE else None


def _epoch(stamp: Any) -> float | None:
    """A release-state time (YYYY-MM-DDTHH:MM:SSZ) as epoch seconds, or None."""
    if not isinstance(stamp, str):
        return None
    try:
        return float(calendar.timegm(time.strptime(stamp, mf.PUBLISHED_FORMAT)))
    except ValueError:
        return None


def _last_answer(last: Mapping | None) -> str:
    answer = last.get("answer") if isinstance(last, Mapping) else None
    return answer if isinstance(answer, str) else ""


def _newer_found(last: Mapping | None, channel: str | None, current: str | None) -> str | None:
    """The version the last check found when it is newer than `current` on `channel`, else None.
    A malformed answer reads as nothing found (fail-closed, NFR-10)."""
    parts = _last_answer(last).split()
    if len(parts) != 2 or parts[0] != "available" or not current or last is None:
        return None
    if last.get("channel") != channel:
        return None
    try:
        return parts[1] if mf.compare(parts[1], current) > 0 else None
    except ValueError:
        return None


class ReleaseSource:
    """The update facts and actions of the release install at `root` (<app>/current).

    Args:
        root: The install's stable root.
        context: () -> updater.Context for this install (the host's, by default); tests pass
            one with their own keyring and dirs.
    """

    def __init__(self, root: str, context: Callable[[], Context] | None = None) -> None:
        self.root = root
        # The root's own app dir in any spelling (<app>/current, a versions/<v> reached by its
        # physical path); the configured app root only for a root that is not under versions/.
        self.layout = lo.Layout(lo.release_app_dir(root) or lo.app_root())
        self._context = context or self._host_context
        self._host: Context | None = None

    def _host_context(self) -> Context:
        """This host's Context, built once (its keyring and ServiceOps do not change while the
        daemon runs)."""
        if self._host is None:
            from igorlm.release import updater
            self._host = dataclasses.replace(updater.default_context(), layout=self.layout)
        return self._host

    # ---- facts ----
    def _running(self) -> tuple[str | None, str | None, tree.ReleaseInfo | None]:
        """(current version, its versions/<v> tree, its RELEASE.json), each None when absent."""
        current = lo.current_version(self.layout)
        root = self.layout.version_dir(current) if current else None
        return current, root, tree.read_info(root) if root else None

    def _channel(self, info: tree.ReleaseInfo | None,
                 root: str | None) -> tuple[str | None, str, str | None]:
        """(channel, token state, why the channel is not usable or None). The token state is
        "set", "built in", "not set" or "not used (public channel)" (a github channel); with
        an unusable channel it says which token files exist (the stored one first)."""
        ctx = self._context()
        try:
            cfg = ch.resolve(info, ctx.config_dir, ctx.env, release_root=root)
        except ch.ChannelError as e:
            if os.path.isfile(os.path.join(ctx.config_dir, ch.TOKEN_FILE)):
                return None, ch.TOKEN_SET, str(e)
            if root and os.path.isfile(tree.embedded_token_path(root)):
                return None, ch.TOKEN_BUILT_IN, str(e)
            return None, ch.TOKEN_NOT_SET, str(e)
        return cfg.channel, cfg.token_state, None

    def facts(self) -> dict:
        """{"kind", "version", "commit", "channel", "channels", "token", "previous",
        "last_check", "available", "check_error", "config_error"}: what Home shows. "token" is
        only "set", "built in" or "not set"."""
        current, root, info = self._running()
        known = state.load(self.layout.state_file) or state.ReleaseState()
        chan, token, config_error = self._channel(info, root)
        answer = _last_answer(known.last_check)
        return {"kind": lo.RELEASE, "version": current,
                "commit": info.commit[:COMMIT_LEN] if info else None, "channel": chan,
                "channels": list(CHANNELS), "token": token,
                "previous": known.previous, "last_check": known.last_check,
                "available": _newer_found(known.last_check, chan, current),
                "check_error": answer if answer.startswith(("failed", "refused")) else None,
                "config_error": config_error}

    def pending(self, facts: Mapping | None = None) -> list[dict]:
        """The version an update would install, in the git path's [{"sha", "subject"}] shape."""
        f = facts or self.facts()
        if not f["available"]:
            return []
        return [{"sha": f["available"], "subject": f"IgorLM {f['available']} from the "
                                                   f"{f['channel']} channel"}]

    def fetched_at(self, facts: Mapping | None = None) -> float | None:
        """When the channel was last checked (epoch seconds), or None."""
        last = (facts or self.facts())["last_check"]
        return _epoch(last.get("at")) if isinstance(last, Mapping) else None

    def freshness(self, boot_commit: str, facts: Mapping | None = None) -> dict:
        """dashboard_state.freshness_facts()'s shape for a release install."""
        f = facts or self.facts()
        return {"boot_commit": boot_commit, "head": f["commit"] or "unknown", "dirty": False,
                "ahead": 0, "behind": 1 if f["available"] else 0,
                "upstream": f"{f['channel']} channel" if f["channel"] else None}

    def state_extra(self, facts: Mapping | None = None) -> dict:
        """GET /settings/api/update's fields beside update_job.answer(): "fetched_at" (the last
        check), "fetch_note" (None), "fetch_error" (the last check's refusal or failure) and
        "release" (facts())."""
        f = facts or self.facts()
        return {"fetched_at": self.fetched_at(f), "fetch_note": None,
                "fetch_error": f["check_error"], "release": f}

    # ---- actions ----
    def check(self) -> Reply:
        """Check for updates, in this process (the release check, recorded in
        release-state.json): 200 {"pending", "behind", "fetched_at", "answer"}; 409 while an
        update holds the release lock; 503 {"error"} for a refusal or a failure."""
        from igorlm.release import updater
        lines: list[str] = []
        code = updater.do_check(dataclasses.replace(self._context(), out=lines.append))
        answer = lines[-1].strip() if lines else ""
        if code == ur.EXIT_OK:
            f = self.facts()
            return 200, {"pending": self.pending(f), "behind": 1 if f["available"] else 0,
                         "fetched_at": self.fetched_at(f), "answer": answer}
        if ur.UPDATE_RUNNING in answer:
            return 409, {"error": ur.UPDATE_RUNNING}
        return 503, {"error": answer or "the check failed"}

    def update_argv(self) -> list[str]:
        """The release update's argv (update_job.release_command)."""
        return update_job.release_command(self.layout.root, "update")

    def rollback_argv(self, restore_state: bool = False) -> list[str]:
        """The release rollback's argv (update_job.release_command)."""
        return update_job.release_command(self.layout.root, "rollback", restore_state)

    def rollback_refusal(self) -> str | None:
        """Why Roll back cannot run now (no previous version kept, or it is incomplete)."""
        known = state.load(self.layout.state_file)
        previous = known.previous if known else None
        if not previous:
            return "no previous version is kept, so there is nothing to roll back to"
        vdir = self.layout.version_dir(previous)
        if not tree.is_complete(vdir):
            return f"the previous version {previous} is not complete ({tree.why_incomplete(vdir)})"
        return None

    def set_channel(self, body: Mapping) -> Reply:
        """POST {"channel": "pilot"|"stable"}: 200 facts(); 400 for another body."""
        name = body.get("channel")
        if name not in CHANNELS:
            return 400, {"error": f"the body must be {{\"channel\": one of {', '.join(CHANNELS)}}}"}
        try:
            ch.write_settings(self._context().config_dir, channel=name)
        except (ch.ChannelError, OSError) as e:
            return 503, {"error": f"the channel could not be saved: {e}"}
        return 200, self.facts()

    def set_token(self, body: Mapping) -> Reply:
        """POST {"token": "..."} or {"clear": true}: 200 {"token": "set"|"built in"|"not set"},
        never the token; 400 for another body or a malformed token (nothing is written)."""
        config = self._context().config_dir
        token, clear = body.get("token"), body.get("clear")
        try:
            if clear is True and token is None:
                ch.clear_token(config)
            elif isinstance(token, str) and clear is None:
                ch.write_token(config, token)
            else:
                return 400, {"error": "the body must be {\"token\": \"...\"} or {\"clear\": true}"}
        except ch.ChannelError:
            return 400, {"error": "the token must be one line of printable ASCII with no spaces"}
        except OSError as e:
            return 503, {"error": f"the token could not be saved ({e.strerror or 'error'})"}
        _current, root, info = self._running()
        return 200, {"token": self._channel(info, root)[1]}
