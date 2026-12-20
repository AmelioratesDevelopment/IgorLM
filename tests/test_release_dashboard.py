#!/usr/bin/env python3
"""The dashboard's update routes on a release install (feature_release_updates FR-13, FR-5;
Task 3.4).

Pinned:

  * T-26  the Settings token route: a token is written to <config>/release-token mode 0600, and
          the reply is exactly {"token": "set"} (clearing: "not set"); the token is in no reply,
          no facts, no update.log and no output; a malformed token is 400 and writes nothing;
  * FR-5  a token built into the running version's tree shows as "built in" (never its value);
          Forget token clears only the stored token, so the answer goes back to "built in";
          the check sends the built-in token to the channel;
  * FR-13 the channel route takes pilot or stable (400 otherwise) and the facts follow it;
  * FR-13 update_source.for_root(): None for a git checkout (the git code path, unchanged),
          a ReleaseSource for <app>/current;
  * IT-5  (in-process half) Check for updates on a release install runs the release check in
          the daemon against a real signed channel: a newer version is 200 with behind 1 and
          that version as the one pending entry, and Home's freshness says so ("pilot channel",
          one update available); a lower channel (EC-11) is 503 with the downgrade reason, kept
          as the update route's fetch_error; after the update installed it, nothing is pending;
  * FR-13 Update and Roll back run the release client on the RESOLVED versions/<v>
          interpreter; Roll back is refused (409) with no previous version kept, and on a git
          install; the Dashboard's token and channel routes answer as above.

The Update and Roll back RUNS (a transient unit that stops and starts the services) are IT-5's
manual half on the laptop: starting one here would stop the host's live IgorLM.

MOCKING (RULE 5): none. A real scratch release install, a real loopback static channel
(StaticServer) with real signatures; the Dashboard is built with the real service-control port
and only routes that never call the service manager, or call it read-only (managed()), are
exercised, with the units named IgorLM-test-... so that even the read is of nobody's units.

Run: <venv>/bin/python tests/test_release_dashboard.py
"""
import contextlib
import dataclasses
import io
import json
import os
import stat
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_client_fixture import (StaticServer, fake_complete_version,  # noqa: E402
                                    publish, release_json, write_static)
from release_fixture import ROOT, MinisignKey  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm import dashboard_api, perf_job, update_source  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.release import (channel, health, layout, service_ops, state, tree,  # noqa: E402
                              updater, verify)

# The Dashboard below is built with the real service-control port. Every route exercised
# refuses before it would act, and the one read it makes (is this process the daemon unit's?)
# is of units that are nobody's: never the IgorLM that may be installed on this machine.
os.environ["IGORLM_DAEMON_UNIT"] = f"IgorLM-test-p{os.getpid()}-daemon.service"
os.environ["IGORLM_BALANCER_UNIT"] = f"IgorLM-test-p{os.getpid()}-balancer.service"

KEY = MinisignKey()
RING = verify.keyring([KEY.public_text()])
TOKEN = "tok-never-shown-0123456789"
BUILT_IN = "built-in-throwaway-9876543210"


class Install:
    """A scratch release install (0.9.3 current) with its config and state dirs and a static
    channel; ReleaseSource built over it with a real Context."""

    def __init__(self, tmp: str) -> None:
        self.app = os.path.join(tmp, "app")
        self.lay = layout.Layout(self.app)
        fake_complete_version(self.lay.versions, "0.9.3")
        layout.switch(self.lay, "0.9.3")
        state.save(self.lay.state_file, state.ReleaseState(current="0.9.3"))
        self.config, self.state = os.path.join(tmp, "config"), os.path.join(tmp, "state")
        os.makedirs(self.config)
        os.makedirs(self.state)
        self.chan = os.path.join(tmp, "chan")
        os.makedirs(self.chan)
        self.srv = StaticServer(self.chan)
        channel.write_settings(self.config, url=self.srv.url + "/", source="static")
        self.source = update_source.ReleaseSource(self.lay.current, context=self.ctx)

    def ctx(self) -> updater.Context:
        return updater.Context(layout=self.lay, config_dir=self.config, state_dir=self.state,
                               ops=service_ops.ManualOps(), health=health.not_checked("test"),
                               ring=RING, env={}, timeout=10, python=sys.version_info[:2])

    def offer(self, version: str) -> None:
        write_static(self.chan, publish(KEY, version))

    def stop(self) -> None:
        self.srv.stop()


@contextlib.contextmanager
def install():
    with tempfile.TemporaryDirectory() as tmp:
        i = Install(os.path.realpath(tmp))        # the spelling the release source resolves to
        try:
            yield i
        finally:
            i.stop()


def t26_the_token_route_answers_only_set_or_not_set():
    with install() as i:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code, reply = i.source.set_token({"token": TOKEN})
            facts = i.source.facts()
        assert (code, reply) == (200, {"token": "set"}), (code, reply)
        path = os.path.join(i.config, "release-token")
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600 or not hostfiles.MODES_ENFORCED
        with open(path) as f:
            assert f.read().strip() == TOKEN
        assert facts["token"] == "set", facts
        for text in (json.dumps(reply), json.dumps(facts), out.getvalue()):
            assert TOKEN not in text, text
        assert not os.path.exists(os.path.join(i.state, "update.log"))
        code, reply = i.source.set_token({"token": "two words"})
        assert code == 400 and "token" not in reply, reply
        with open(path) as f:
            assert f.read().strip() == TOKEN, "a refused token replaced the stored one"
        assert i.source.set_token({"clear": True}) == (200, {"token": "not set"})
        assert not os.path.exists(path)
        assert i.source.set_token({"token": 5})[0] == 400
        assert i.source.set_token({})[0] == 400


def fr5_a_built_in_token_shows_as_built_in_and_survives_forget():
    with install() as i:
        vdir = i.lay.version_dir("0.9.3")
        with open(os.path.join(vdir, "RELEASE.json"), "wb") as f:
            f.write(release_json("0.9.3", url=i.srv.url + "/", source="static"))
        path = tree.embedded_token_path(vdir)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(BUILT_IN + "\n")
        os.chmod(path, 0o600)
        assert i.source.facts()["token"] == "built in"
        assert i.source.set_token({"token": TOKEN}) == (200, {"token": "set"})
        assert i.source.set_token({"clear": True}) == (200, {"token": "built in"})
        assert os.path.isfile(path), "Forget token removed the built-in token"
        channel.write_settings(i.config, channel="pilot")
        with open(os.path.join(i.config, channel.SETTINGS_FILE), "w") as f:
            f.write("{broken")                      # an unusable channel setting
        facts = i.source.facts()
        assert facts["config_error"] and facts["token"] == "built in", facts
        os.unlink(os.path.join(i.config, channel.SETTINGS_FILE))
        i.offer("0.9.4")
        assert i.source.check()[0] == 200
        assert (f"token {BUILT_IN}" in [a for _p, a in i.srv.seen]), "the built-in was not sent"
        for text in (json.dumps(i.source.facts()), json.dumps(i.source.state_extra())):
            assert BUILT_IN not in text, text


def fr13_the_channel_route_takes_pilot_or_stable():
    with install() as i:
        assert i.source.facts()["channel"] == "pilot"
        code, reply = i.source.set_channel({"channel": "stable"})
        assert code == 200 and reply["channel"] == "stable", reply
        assert i.source.set_channel({"channel": "nightly"})[0] == 400
        assert i.source.set_channel({})[0] == 400
        assert i.source.facts()["channel"] == "stable"


def fr13_for_root_tells_a_checkout_from_a_release():
    with install() as i:
        assert isinstance(update_source.for_root(i.lay.current), update_source.ReleaseSource)
    assert update_source.for_root(ROOT) is None         # this checkout: the git path


def it5_check_finds_a_newer_version_and_refuses_a_lower_channel():
    with install() as i:
        i.offer("0.9.4")
        code, reply = i.source.check()
        assert code == 200, reply
        assert reply["behind"] == 1 and reply["pending"][0]["sha"] == "0.9.4", reply
        assert isinstance(reply["fetched_at"], float), reply
        fresh = i.source.freshness("0" * 7)
        assert (fresh["behind"], fresh["upstream"], fresh["dirty"]) == (1, "pilot channel", False)
        extra = i.source.state_extra()
        assert extra["fetch_error"] is None and extra["release"]["available"] == "0.9.4", extra
        # The update installed it: nothing is pending although the last check said 0.9.4.
        fake_complete_version(i.lay.versions, "0.9.4")
        layout.switch(i.lay, "0.9.4")
        assert i.source.pending() == [] and i.source.freshness("x")["behind"] == 0
        # EC-11: the channel is now lower than what runs.
        i.offer("0.9.2")
        code, reply = i.source.check()
        assert code == 503 and "downgrade" in reply["error"], (code, reply)
        assert "downgrade" in (i.source.state_extra()["fetch_error"] or ""), i.source.state_extra()


def fr13_update_and_rollback_run_the_resolved_version():
    with install() as i:
        argv = i.source.update_argv()
        assert argv[0] == tree.venv_python(i.lay.version_dir("0.9.3")), argv
        # no argument goes through `current` (the job switches it under itself)
        assert argv[-1] == "update" and layout.CURRENT not in " ".join(argv), argv
        assert i.source.rollback_refusal() is not None, "rollback offered with no previous"
        fake_complete_version(i.lay.versions, "0.9.4")
        layout.switch(i.lay, "0.9.4")
        state.save(i.lay.state_file, state.ReleaseState(current="0.9.4", previous="0.9.3"))
        assert i.source.rollback_refusal() is None
        assert i.source.facts()["previous"] == "0.9.3"
        back = i.source.rollback_argv(restore_state=True)
        assert back[-2:] == ["rollback", "--restore-state"], back


def _dashboard(repo: str, release) -> dashboard_api.Dashboard:
    ident = dashboard_api.identity("boot-test", repo, "0000000")
    return dashboard_api.Dashboard(ident, lambda: perf_job.Runner("/nonexistent/r.html", "b"),
                                   dashboard_api.SYSTEMD, lambda: None, delay_s=3600.0,
                                   update_dir=tempfile.mkdtemp(), release=release)


def fr13_the_dashboard_routes_use_the_release_source():
    with install() as i:
        d = _dashboard(i.lay.current, i.source)
        assert d.release_token({"token": TOKEN}) == (200, {"token": "set"})
        assert d.release_channel({"channel": "stable"})[0] == 200
        # Each route below must refuse before Updater.launch: this Dashboard has the real
        # systemd control port, so the preconditions are asserted first (no run can start).
        assert i.source.rollback_refusal() is not None
        code, reply = d.rollback({})
        assert code == 409 and "previous" in reply["error"], reply   # none kept
        assert d.rollback({"restore_state": "yes"})[0] == 400
        assert d.update({"stash": True})[0] == 400                   # nothing to set aside
    git = _dashboard(ROOT, None)
    assert git.rollback({})[0] == 409
    assert git.release_token({"token": TOKEN})[0] == 409
    assert git.release_channel({"channel": "stable"})[0] == 409


if __name__ == "__main__":
    fx.run([t26_the_token_route_answers_only_set_or_not_set,
            fr5_a_built_in_token_shows_as_built_in_and_survives_forget,
            fr13_the_channel_route_takes_pilot_or_stable,
            fr13_for_root_tells_a_checkout_from_a_release,
            it5_check_finds_a_newer_version_and_refuses_a_lower_channel,
            fr13_update_and_rollback_run_the_resolved_version,
            fr13_the_dashboard_routes_use_the_release_source])
