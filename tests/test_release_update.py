#!/usr/bin/env python3
"""End-to-end tests of `python -m igorlm.release check|update|rollback|status|config`
(feature_release_updates FR-5..FR-10, FR-16, NFR-3; Tasks 2.7 and 2.9), with no test double.

Every piece is real: a scratch app root with real version trees (THIS work tree's runtime files,
the real install.sh among them) and real venvs (built by igorlm.release.venv from the base
interpreter, offline: empty locks), a static channel served by a real loopback HTTP server, real
Ed25519 signatures, the manual ServiceOps (it stops and starts nothing; its refresh runs the
REAL `<app>/current/install.sh --refresh` with a scratch HOME, IGORLM_SKIP_SERVICES=1 and the
system PATH, release_install_fixture.installer_env, so no systemctl call changes anything and
nothing of the operator's HOME is touched), and the real port health probe against real loopback
listeners on ephemeral ports (never 1234-1237).

The installer's venv step needs mcp and uvicorn importable from the version's venv; an offline
venv has neither, so the installer's environment makes this suite's own site-packages a site
directory of every Python it starts (the venv's interpreter is the same Python): PYTHONPATH
names a directory whose sitecustomize.py calls site.addsitedir() on them. A site directory,
not a bare PYTHONPATH entry, because only a site directory's .pth files are read, and on
Windows mcp imports pywin32, which is found through one. That is environment, not a double:
the installer, the venv and the update client all run unchanged.

  * T-12  `check` answers "available 0.9.4", exit 0, and caches the answer with its time;
  * FR-7  `update` downloads, verifies, stages, builds the venv, smoke-tests, switches, refreshes
          from <app>/current (the real installer registers <app>/current: the igorlmctl
          link, the unit, the install pointer), health-checks, records current/previous, prints
          "updated to"; a second `update` is "already current";
  * IT-3 analogue: with the health ports closed, `update` rolls back by itself ("rolled back
          to 0.9.3"), exit 1, current unchanged;
  * T-20 / FR-16: an update across a state_schema rise snapshots first; `rollback` is then
          refused (exit 2, state-schema) until `--restore-state`, which restores the snapshot;
  * FR-8  `rollback` switches to the kept previous version with no network request;
  * EC-12 rollback with no previous, or a previous whose venv is broken: refused, current
          untouched;
  * T-13 / EC-11 a lower channel is refused with exit 2 and changes nothing;
  * EC-9 analogue: an update while another holds the update lock is refused "an update is
          running";
  * FR-5  `config --token-stdin` stores the token 0600 and no output ever shows it; `status`
          says only "token: set";
  * FR-5  (pre-beta decision 1) a release whose tree carries the built-in channel token:
          `status` says "token: built in", the update sends it to the channel, the new version's
          own built-in token lands 0600, and no output shows it; `config --clear-token` keeps it;
  * EC-25 the detached job's argv names the resolved versions/<v> interpreter and tree, never
          `current`;
  * while the update lock is held, check and repair are refused and status shows the state
          without repairing (a repair never races a switch);
  * an unreadable release-state.json is set aside for a human and rebuilt from the link alone:
    no previous version is guessed, so a rollback is refused;
  * the command line, started as a detached update starts it (`python -I -c ...`, which
    ignores PYTHONUTF8), writes UTF-8 with "\\n" line ends whatever the locale: text outside
    the console's code page (here the app root's own name) never ends a run.

Run: <venv>/bin/python tests/test_release_update.py
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import sysconfig
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
import release_install_fixture as rif  # noqa: E402
from release_client_fixture import (HealthyStack, StaticServer,  # noqa: E402
                                    fake_complete_version, publish, write_static)
from release_fixture import ROOT, MinisignKey  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm import ctl_link  # noqa: E402
from igorlm import service_control as sc  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import launchers  # noqa: E402
from igorlm.release import __main__ as cli  # noqa: E402
from igorlm.release import (  # noqa: E402
    channel,
    health,
    layout,
    service_ops,
    stage,
    state,
    tree,
    updater,
    venv,
    verify,
)

KEY = MinisignKey()
RING = verify.keyring([KEY.public_text()])
BASE = [os.path.realpath(sys.executable)]
# Whether a unit is a file under the home (systemd) that fr7 can read back; where a unit is a
# scheduled task, IGORLM_SKIP_SERVICES=1 registers none.
UNIT_FILES = sc.unit_path("igorlm.service") is not None
TOKEN = "tok-never-printed-123"
BUILT_IN = "built-in-never-printed-456"
SUITE_SITES = tuple(dict.fromkeys((sysconfig.get_path("purelib"),
                                   sysconfig.get_path("platlib"))))


def suite_site(tmp: str) -> str:
    """A directory for PYTHONPATH that makes this suite's site-packages site directories of
    the Python started with it (module docstring)."""
    d = os.path.join(tmp, "suite-site")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "sitecustomize.py"), "w", encoding="utf-8") as f:
        f.write("import site\n" + "".join(f"site.addsitedir({p!r})\n" for p in SUITE_SITES))
    return d


class World:
    """A scratch install: app root, config and state dirs, a scratch HOME the real installer
    registers into, a static channel, a healthy stack."""

    def __init__(self, tmp: str, first: str = "0.9.3", first_schema: int = 1,
                 built_in: bool = False) -> None:
        self.tmp = tmp
        self.lay = layout.Layout(os.path.join(tmp, "app"))
        self.home = os.path.join(tmp, "home")
        self.config = os.path.join(tmp, "config")
        self.state = os.path.join(tmp, "state")
        for d in (self.home, self.config, self.state):
            os.makedirs(d)
        with open(os.path.join(self.state, "install.json"), "w") as f:
            f.write('{"root": "before"}')
        self.chan = os.path.join(tmp, "chan")
        os.makedirs(self.chan)
        self.srv = StaticServer(self.chan)
        self.stack = HealthyStack()
        self.built_in = built_in
        self.installer_env = rif.installer_env(self.home, IGORLM_APP_DIR=self.lay.root,
                                               PYTHONPATH=suite_site(tmp))
        self.install_first(first, first_schema)
        channel.write_settings(self.config, url=self.srv.url + "/", source="static")

    def zip(self, version: str, schema: int = 1) -> bytes:
        """A real-runtime release of `version`; with the built-in token when `built_in`, its
        RELEASE.json then naming this channel (the built-in goes to that origin only)."""
        if not self.built_in:
            return rif.real_release_zip(version, state_schema=schema)
        return rif.real_release_zip(version, state_schema=schema, url=self.srv.url + "/",
                                    source="static",
                                    extra={tree.EMBEDDED_TOKEN: (BUILT_IN + "\n").encode()})

    def install_first(self, version: str, schema: int) -> None:
        """What adopt does: extract a release into versions/<v>, build its venv, point current
        at it."""
        zpath = os.path.join(self.tmp, f"first-{version}.zip")
        with open(zpath, "wb") as f:
            f.write(self.zip(version, schema))
        stage.safe_extract(zpath, self.lay.version_dir(version), prefix=f"igorlm-{version}")
        venv.build(self.lay.version_dir(version), BASE, timeout=300)
        layout.switch(self.lay, version)
        state.save(self.lay.state_file, state.ReleaseState(current=version))

    def offer(self, version: str, state_schema: int = 1) -> None:
        write_static(self.chan, publish(KEY, version, archive=self.zip(version, state_schema),
                                        state_schema=state_schema))

    def ctx(self, healthy: bool = True) -> updater.Context:
        ports = self.stack.ports if healthy else (1, 1)
        probe = health.port_probe(*ports, wait_s=1.0 if not healthy else 10.0, interval_s=0.1)
        return updater.Context(layout=self.lay, config_dir=self.config, state_dir=self.state,
                               ops=service_ops.ManualOps(env=self.installer_env), health=probe,
                               ring=RING, env={}, timeout=10, smoke_modules=("igorlm.release",),
                               python=sys.version_info[:2], installer_env=self.installer_env)

    def run(self, *argv: str, healthy: bool = True, stdin: str = "") -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main(list(argv), ctx=self.ctx(healthy), stdin=io.StringIO(stdin))
        text = out.getvalue()
        assert TOKEN not in text and BUILT_IN not in text, "a token was printed"
        return code, text

    def current(self) -> str | None:
        return layout.current_version(self.lay)

    def registered_root(self) -> str | None:
        """The root the real installer's install pointer names in the scratch HOME."""
        try:
            with open(os.path.join(self.home, ".local", "state", "igorlm", "install.json")) as f:
                return json.load(f).get("root")
        except FileNotFoundError:
            return None

    def stop(self) -> None:
        self.srv.stop()
        self.stack.stop()


@contextlib.contextmanager
def world(**kw):
    with tempfile.TemporaryDirectory() as tmp:
        w = World(os.path.realpath(tmp), **kw)    # the spelling an installer registers by
        try:
            yield w
        finally:
            w.stop()


def t12_check_reports_available_and_caches_it():
    with world() as w:
        w.offer("0.9.4")
        code, out = w.run("check")
        assert (code, out.strip().splitlines()[-1]) == (0, "available 0.9.4"), (code, out)
        st = state.load(w.lay.state_file)
        assert st.last_check["answer"] == "available 0.9.4", st.last_check
        assert st.seen == {"pilot": "2026-11-23T12:00:00Z"}, st.seen


def fr7_update_installs_switches_and_records():
    with world() as w:
        w.offer("0.9.4")
        code, out = w.run("update")
        assert code == 0, out
        assert "  updated to 0.9.4 (was 0.9.3)" in out, out
        assert w.current() == "0.9.4"
        st = state.load(w.lay.state_file)
        assert (st.current, st.previous) == ("0.9.4", "0.9.3"), st
        assert w.registered_root() == w.lay.current, (w.registered_root(), out)
        link = ctl_link.link_path(w.home)        # a symlink; on Windows a launcher script
        assert launchers.link_text(link) == ctl_link.target(w.lay.current), link
        if UNIT_FILES:
            unit = os.path.join(w.home, ".config", "systemd", "user", "igorlm.service")
            with open(unit, encoding="utf-8") as f:
                assert w.lay.current + "/" in f.read(), "the unit does not name <app>/current"
        else:
            print("  (the units are scheduled tasks here and are not registered under "
                  "IGORLM_SKIP_SERVICES=1: tests/test_hostos_install.py checks them)")
        assert os.path.isfile(venv.venv_python(w.lay.version_dir("0.9.4")))
        code, out = w.run("update")
        assert code == 0 and "already current at 0.9.4" in out, (code, out)


def it3_an_unhealthy_start_rolls_back_by_itself():
    with world() as w:
        w.offer("0.9.4")
        code, out = w.run("update", healthy=False)
        assert code == 1, (code, out)
        assert "  rolled back to 0.9.3: " in out, out
        assert w.current() == "0.9.3"
        assert state.load(w.lay.state_file).current == "0.9.3"


def t20_a_schema_rise_snapshots_and_guards_the_rollback():
    with world() as w:
        w.offer("0.9.4", state_schema=2)
        code, out = w.run("update")
        assert code == 0, out
        snap = os.path.join(w.state, "backups", "pre-0.9.4")
        assert os.path.isfile(os.path.join(snap, "state", "install.json")), out
        with open(os.path.join(w.state, "install.json"), "w") as f:
            f.write('{"root": "after"}')
        code, out = w.run("rollback")
        assert code == 2 and "state-schema" in out and "--restore-state" in out, (code, out)
        assert w.current() == "0.9.4"
        code, out = w.run("rollback", "--restore-state")
        assert code == 0 and "rolled back to 0.9.3 (was 0.9.4)" in out, (code, out)
        assert w.current() == "0.9.3"
        with open(os.path.join(w.state, "install.json")) as f:
            assert f.read() == '{"root": "before"}'


def fr8_rollback_needs_no_network():
    with world() as w:
        w.offer("0.9.4")
        assert w.run("update")[0] == 0
        seen = len(w.srv.seen)
        code, out = w.run("rollback")
        assert code == 0 and w.current() == "0.9.3", (code, out)
        assert len(w.srv.seen) == seen, "rollback made a request"
        st = state.load(w.lay.state_file)
        assert (st.current, st.previous) == ("0.9.3", "0.9.4"), st


def ec12_rollback_without_a_usable_previous_is_refused():
    with world() as w:
        code, out = w.run("rollback")
        assert code == 2 and "no previous version" in out, (code, out)
        w.offer("0.9.4")
        assert w.run("update")[0] == 0
        os.unlink(venv.venv_python(w.lay.version_dir("0.9.3")))
        code, out = w.run("rollback")
        assert code == 2 and "0.9.3" in out and "not complete" in out, (code, out)
        assert w.current() == "0.9.4"


def t13_a_lower_channel_is_refused_and_changes_nothing():
    with world(first="0.9.6") as w:
        w.offer("0.9.4")
        code, out = w.run("update")
        assert code == 2 and "pilot is at 0.9.4, you have 0.9.6" in out, (code, out)
        assert w.current() == "0.9.6"
        assert not os.path.exists(w.lay.version_dir("0.9.4"))


def ec9_an_update_while_one_runs_is_refused():
    with world() as w:
        w.offer("0.9.4")
        with updater.single_flight(w.lay) as held:
            assert held
            code, out = w.run("update")
        assert code == 2 and "an update is running" in out, (code, out)
        assert w.current() == "0.9.3"


def fr5_the_token_is_stored_privately_and_never_shown():
    with world() as w:
        code, out = w.run("config", "--token-stdin", stdin=TOKEN + "\n")
        assert code == 0, out
        path = os.path.join(w.config, channel.TOKEN_FILE)
        assert os.stat(path).st_mode & 0o777 == 0o600 or not hostfiles.MODES_ENFORCED
        code, out = w.run("status")
        assert code == 0 and "token: set" in out and "current: 0.9.3" in out, out
        code, out = w.run("config", "--channel", "stable")
        assert code == 0 and channel.resolve(None, w.config, {}).channel == "stable", out
        code, out = w.run("config", "--clear-token")
        assert code == 0 and not os.path.exists(path)


def fr5_a_built_in_token_is_used_and_never_shown():
    with world(built_in=True) as w:
        code, out = w.run("status")
        assert code == 0 and "token: built in" in out, out
        w.offer("0.9.4")
        code, out = w.run("update")
        assert code == 0 and "updated to 0.9.4" in out, out
        sent = {auth for _path, auth in w.srv.seen}
        assert f"token {BUILT_IN}" in sent, sent
        new = tree.embedded_token_path(w.lay.version_dir("0.9.4"))
        assert os.stat(new).st_mode & 0o777 == 0o600 or not hostfiles.MODES_ENFORCED, \
            oct(os.stat(new).st_mode)
        with open(new, encoding="utf-8") as f:
            assert f.read().strip() == BUILT_IN
        code, out = w.run("config", "--token-stdin", stdin=TOKEN + "\n")
        assert code == 0 and "token set" in out, out
        code, out = w.run("config", "--clear-token")
        assert code == 0 and "token built in" in out, out
        assert os.path.isfile(new), "--clear-token removed the built-in token"


def t_a_signature_problem_refuses_the_update_before_any_download():
    with world() as w:
        rel = publish(MinisignKey(), "0.9.4")
        write_static(w.chan, rel)
        code, out = w.run("update")
        assert code == 2 and "signature" in out, (code, out)
        assert not any(p.endswith(".zip") for p, _ in w.srv.seen), w.srv.seen
        assert w.current() == "0.9.3"


def ec25_the_detached_job_runs_from_the_resolved_version_never_through_current():
    with world() as w:
        argv = updater.detached_argv(w.lay, ["update"])
        vdir = w.lay.version_dir("0.9.3")
        assert argv[0] == venv.venv_python(vdir) and os.path.isfile(argv[0]), argv
        assert argv[-1] == "update" and argv[1] == "-I", argv
        assert not any(os.sep + "current" + os.sep in a or a.endswith(os.sep + "current")
                       for a in argv), argv
        assert repr(vdir) in argv[3], argv


def t_check_status_and_repair_wait_for_a_running_update():
    with world() as w:
        w.offer("0.9.4")
        layout.switch(w.lay, "0.9.3")
        with updater.single_flight(w.lay):
            assert w.run("check")[0] == 2
            assert w.run("repair")[0] == 2
            code, out = w.run("status")
        assert code == 0 and "no repair" in out, out


def t_an_unreadable_state_is_set_aside_and_nothing_is_guessed():
    with world() as w:
        w.offer("0.9.4")
        assert w.run("update")[0] == 0
        with open(w.lay.state_file, "w") as f:
            f.write('{"current": "0.9.4", "previous": "0.9')          # truncated
        code, out = w.run("rollback")
        assert code == 2 and "unreadable" in out and "no previous version" in out, (code, out)
        assert w.current() == "0.9.4"
        kept = [n for n in os.listdir(w.lay.root) if ".unreadable-" in n]
        assert len(kept) == 1, os.listdir(w.lay.root)


def t_repair_runs_first():
    with world() as w:
        w.offer("0.9.4")
        assert w.run("update")[0] == 0
        layout.switch(w.lay, "0.9.3")              # a crash after a switch, before the state
        code, out = w.run("status")
        st = state.load(w.lay.state_file)
        assert (st.current, st.previous) == ("0.9.3", "0.9.4"), (st, out)


def t_the_command_line_writes_utf8_whatever_the_locale():
    """`status` of an install whose app root has a name no Western code page holds, run in a
    child started the way updater.detached_argv starts the job (isolated: PYTHONUTF8 is not
    read), with its output going to a pipe as it goes to update.log: exit 0, and the path is
    there in UTF-8. The child's home is a scratch directory and IGORLM_SKIP_SERVICES=1, so it
    asks no service manager and probes no port."""
    with tempfile.TemporaryDirectory() as tmp:
        lay = layout.Layout(os.path.join(tmp, "app ✗ テスト"))
        fake_complete_version(lay.versions, "0.9.3")
        layout.switch(lay, "0.9.3")
        home = os.path.join(tmp, "home")
        os.makedirs(home)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("IGORLM_", "PYTHON", "LC_", "LANG"))}
        env.update(rif.home_vars(home), IGORLM_APP_DIR=lay.root, IGORLM_SKIP_SERVICES="1")
        argv = [sys.executable, "-I", "-c", updater._SELF_START.format(root=ROOT), "status"]
        r = subprocess.run(argv, env=env, capture_output=True, timeout=120,
                           stdin=subprocess.DEVNULL)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert f"app: {lay.root}\n".encode("utf-8") in r.stdout, r.stdout
        assert b"current: 0.9.3" in r.stdout and b"\r\n" not in r.stdout, r.stdout


if __name__ == "__main__":
    fx.run([t12_check_reports_available_and_caches_it, fr7_update_installs_switches_and_records,
            it3_an_unhealthy_start_rolls_back_by_itself,
            t20_a_schema_rise_snapshots_and_guards_the_rollback, fr8_rollback_needs_no_network,
            ec12_rollback_without_a_usable_previous_is_refused,
            t13_a_lower_channel_is_refused_and_changes_nothing,
            ec9_an_update_while_one_runs_is_refused,
            fr5_the_token_is_stored_privately_and_never_shown,
            fr5_a_built_in_token_is_used_and_never_shown,
            t_a_signature_problem_refuses_the_update_before_any_download,
            ec25_the_detached_job_runs_from_the_resolved_version_never_through_current,
            t_check_status_and_repair_wait_for_a_running_update,
            t_an_unreadable_state_is_set_aside_and_nothing_is_guessed, t_repair_runs_first,
            t_the_command_line_writes_utf8_whatever_the_locale])
