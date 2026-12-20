#!/usr/bin/env python3
"""Install identity on a release layout (bug_release_install_fresh_findings D1, Phase A).

On a release install the units, the launcher entry and the daemon name `<app>/current`, while a
process started with `cd <app>/current && python3 -m ...` (what `igorlmctl open` does) sees its
own files under the physical `<app>/versions/<v>`: Python puts `os.getcwd()` on sys.path, and
the Linux kernel resolves it. (Windows keeps a working directory as it was spelled, so there
the same process sees `<app>/current`; the physical spelling is what a process started in
`versions/<v>` sees, on both systems, and RT-01 starts one each way.)
These tests build real `app/{versions/<v>, current -> versions/<v>}`
layouts (release_install_fixture.release_app: a real copy of the shipped runtime files) and ask
real interpreter subprocesses, started exactly that way, who they are.

  * RT-01  `launch.repo_root()` under `cd <app>/current && python3 -m` is `<app>/current`;
  * RT-02  decide() over the resolver gather() uses, fed `service_control.parse_show()` facts of
           `systemctl show` text whose ExecStart is rendered from the tree's own systemd/*.service
           with `<app>/current` (as install.sh renders it), both inactive and the daemon silent:
           START balancer, START daemon (it was FOREIGN_UNIT twice, fatal);
  * RT-03  a daemon answering with `<app>/current`, the launcher in either spelling: no
           FOREIGN_DAEMON; a sibling app's `current` and a checkout still are foreign;
  * RT-04  `catalog_panel.REPO` (the daemon's `daemon.repo`) is `<app>/current` whether the tree
           is imported through `<app>/current` or from cwd `<app>/current` with `python3 -m`;
  * RT-05  the launcher's `?checkout=` carries that same canonical string;
  * RT-06  EC-2: a launcher run from `versions/0.9.0` while `current` points at 0.9.2 calls the
           units foreign (they are not its version), and its advice names
           `<app>/current/install.sh --refresh --force` (FR-15);
  * RT-07  EC-3: the app reached through a symlinked parent; units written with that unresolved
           spelling, the launcher run through the resolved one: START;
  * RT-08b FR-6: `update_source.ReleaseSource(root).layout` is the root's own app dir for
           `<app>/current` and for `<app>/versions/<v>`, with IGORLM_APP_DIR elsewhere;
  * FR-15 on Home: the daemon's Home answer carries `dashboard_api.install_advice()` (this
           host's release root, its versions/ dir and launch.install_fix() of it), and
           home.html's own fixFor(), run in node, picks the release's installer for that root or
           one of its versions and INSTALL_FIX for a sibling or a checkout;
  * L7     the launcher's notices call a release an "install" and a checkout a "checkout".

RTM-01 (the end-to-end `igorlmctl open` with TM-3's fake systemctl and opener) is not here:
writing it was refused by this session's permission system on 2026-11-23, and the user deferred
it on 2026-11-24 (the plan's Mocking Decisions: the laptop M-A1 run on 0.9.2 is the end-to-end
proof).

No double of anything: the probe below is a driver run with `python3 -m`, every layout is real
directories and links (igorlm/hostos/links.py: a symlink, a junction on Windows), and the
"systemctl show" text is the unit file the tree ships, rendered and laid out as systemd prints it. Nothing runs systemctl, opens a port or touches $HOME.

Run: python3 tests/test_release_symlink_identity.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_install_fixture import ROOT, home_vars, release_app, release_tree  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm import dashboard_api  # noqa: E402
from igorlm import launch  # noqa: E402
from igorlm import service_control as sc  # noqa: E402
from igorlm import update_source  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import links as hostlinks  # noqa: E402
from igorlm.release import layout  # noqa: E402

BASE = "http://127.0.0.1:9"                      # only formatted into a URL, never contacted
BALANCER, DAEMON = "igorlm-balancer.service", "igorlm.service"
PROBE = '''\
import json, sys
from igorlm import catalog_panel, launch, service_control as sc
repo = launch.repo_root()
out = {"launch_file": launch.__file__, "repo_root": repo, "catalog_repo": catalog_panel.REPO,
       "page_url": launch.page_url(sys.argv[1], repo)}
if len(sys.argv) > 2:
    with open(sys.argv[2], encoding="utf-8") as f:
        shows = json.load(f)
    bal = sc.parse_show(%(bal)r, shows["balancer"], 0.0, 0.0)
    dmn = sc.parse_show(%(dmn)r, shows["daemon"], 0.0, 0.0)
    facts = launch.resolved_facts(repo, bal, dmn, launch.Answer(False))
    out["actions"] = [[a.kind, a.unit, a.fatal, a.detail] for a in launch.decide(facts)]
print(json.dumps(out))
''' % {"bal": BALANCER, "dmn": DAEMON}


# ---- fixtures ------------------------------------------------------------------------------------
def probe_dir(tmp: str) -> str:
    """A directory holding identity_probe.py, outside every tree under test."""
    d = os.path.join(tmp, "probe")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "identity_probe.py"), "w", encoding="utf-8") as f:
        f.write(PROBE)
    return d


def run_probe(tmp: str, cwd: str, *, path_first: str | None = None,
              shows: dict | None = None) -> dict:
    """`python3 -m identity_probe` in `cwd`, as do_open runs `python3 -m igorlm.launch`.

    sys.path[0] is then os.getcwd() (physical). `path_first` puts a tree on PYTHONPATH instead,
    spelled as given (a script started through `<app>/current`, as the units start the daemon).
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "IGORLM_"))}
    env.update(home_vars(os.path.join(tmp, "home")), PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(p for p in (path_first, probe_dir(tmp)) if p))
    args = [sys.executable, "-m", "identity_probe", BASE]
    if shows is not None:
        shows_file = os.path.join(tmp, "shows.json")
        with open(shows_file, "w", encoding="utf-8") as f:
            json.dump(shows, f)
        args.append(shows_file)
    r = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, timeout=120,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def show_text(tree: str, unit_file: str, repo: str) -> str:
    """`systemctl show -p LoadState -p ActiveState -p ExecStart ...` of an installed, inactive
    unit whose file is `tree`/systemd/`unit_file` rendered as install.sh renders it
    (`sed s#__REPO__#$REPO#g`)."""
    with open(os.path.join(tree, "systemd", unit_file), encoding="utf-8") as f:
        rendered = f.read().replace("__REPO__", repo)
    line = next(ln for ln in rendered.splitlines() if ln.startswith("ExecStart="))
    argv = line[len("ExecStart="):].split()
    return ("LoadState=loaded\nActiveState=inactive\nMainPID=0\n"
            f"ExecStart={{ path={argv[0]} ; argv[]={' '.join(argv)} ; ignore_errors=no ; "
            "start_time=[n/a] ; stop_time=[n/a] ; pid=0 ; code=(null) ; status=0/0 }\n"
            "ActiveEnterTimestampMonotonic=0\n")


def shows_for(tree: str, repo: str) -> dict:
    return {"balancer": show_text(tree, "igorlm-balancer.service", repo),
            "daemon": show_text(tree, "igorlm.service", repo)}


def unit(name: str, tree: str, repo: str, active: bool) -> sc.UnitFacts:
    text = show_text(tree, "igorlm-balancer.service" if name == BALANCER
                     else "igorlm.service", repo)
    if active:
        text = text.replace("ActiveState=inactive", "ActiveState=active")
    return sc.parse_show(name, text, 0.0, 0.0)


def kinds(actions) -> list:
    return [(a[0], a[1]) for a in actions]


# ---- tests ---------------------------------------------------------------------------------------
def rt01_rt04_rt05_the_launcher_and_the_daemon_name_current_however_started():
    with tempfile.TemporaryDirectory(prefix="igorlm-ident-") as tmp:
        current = release_app(os.path.join(tmp, "app"), "0.9.0")
        canonical = os.path.join(os.path.realpath(os.path.join(tmp, "app")), "current")
        physical = os.path.realpath(current)
        # cwd <app>/current with python3 -m: on Linux Python imports the tree by its physical
        # path (the kernel resolved the working directory), on Windows by the spelling given.
        # A process started in versions/<v> imports it by the physical path on both.
        by_cwd = run_probe(tmp, current)
        by_physical = run_probe(tmp, physical)
        assert by_physical["launch_file"].startswith(physical + os.sep), by_physical
        if not WINDOWS:
            assert by_cwd["launch_file"].startswith(physical + os.sep), by_cwd   # the precondition
        for seen in (by_cwd, by_physical):
            assert seen["repo_root"] == canonical, seen                          # RT-01
            assert seen["catalog_repo"] == canonical, seen                       # RT-04 (b)
        assert by_physical["page_url"] == by_cwd["page_url"], (by_physical, by_cwd)
        # the script path through <app>/current (how the unit starts the daemon)
        by_path = run_probe(tmp, tmp, path_first=current)
        assert by_path["catalog_repo"] == canonical, by_path                     # RT-04 (a)
        assert by_path["repo_root"] == canonical, by_path
        # RT-05: ?checkout= is the string the daemon reports, so home.html's samePath agrees
        want = BASE + launch.PAGE.format(checkout=urllib.parse.quote(canonical, safe=""))
        assert by_cwd["page_url"] == want == by_path["page_url"], (by_cwd, by_path)


def rt02_a_release_launcher_starts_its_own_stopped_units():
    with tempfile.TemporaryDirectory(prefix="igorlm-ident-") as tmp:
        current = release_app(os.path.join(tmp, "app"), "0.9.0")
        registered = layout.stable_root(current)          # install.sh's REPO (layout stable-root)
        out = run_probe(tmp, current, shows=shows_for(current, registered))
        assert kinds(out["actions"]) == [("start", BALANCER), ("start", DAEMON)], out["actions"]


def rt03_a_daemon_serving_current_is_not_foreign_in_either_spelling():
    with tempfile.TemporaryDirectory(prefix="igorlm-ident-") as tmp:
        current = release_app(os.path.join(tmp, "app"), "0.9.0")
        sibling = release_app(os.path.join(tmp, "app2"), "0.9.0")
        checkout = os.path.join(tmp, "IgorLM")
        os.makedirs(os.path.join(checkout, ".git"))
        served = layout.stable_root(current)
        bal, dmn = (unit(BALANCER, current, served, True), unit(DAEMON, current, served, True))
        for launcher in (current, os.path.realpath(current), served):
            facts = launch.resolved_facts(launcher, bal, dmn, launch.Answer(True, served))
            assert launch.decide(facts) == [], (launcher, launch.decide(facts))
        for other in (layout.stable_root(sibling), checkout):
            facts = launch.resolved_facts(served, bal, dmn, launch.Answer(True, other))
            actions = launch.decide(facts)
            assert [(a.kind, a.unit) for a in actions] == [(launch.FOREIGN_DAEMON, None)], other
            # L7: a release launcher speaks of an install, not a checkout
            assert actions[0].detail.startswith("the daemon serves another install ("), actions
        # ... and a checkout's launcher still of a checkout
        facts = launch.resolved_facts(checkout, bal, dmn, launch.Answer(True, served))
        actions = launch.decide(facts)
        assert actions[-1].detail.startswith("the daemon serves another checkout ("), actions
        assert all("not this checkout (" in a.detail for a in actions[:-1]), actions


def rt06_ec2_a_launcher_of_a_version_that_is_not_current_calls_the_units_foreign():
    with tempfile.TemporaryDirectory(prefix="igorlm-ident-") as tmp:
        app = os.path.join(tmp, "app")
        release_app(app, "0.9.2")                          # current -> versions/0.9.2
        old = os.path.join(app, "versions", "0.9.0")
        release_tree(old, "0.9.0")
        current = os.path.join(app, "current")
        out = run_probe(tmp, old, shows=shows_for(current, layout.stable_root(current)))
        assert out["repo_root"] == os.path.realpath(old), out
        assert kinds(out["actions"]) == [("foreign-unit", BALANCER), ("foreign-unit", DAEMON)], \
            out["actions"]
        # the release's own installer through <app>/current (launch.install_fix words it for
        # this system; tests/test_launch.py fr15 owns the wording)
        fix = launch.install_fix(os.path.join(os.path.realpath(app), "current"))
        assert "current" in fix and fix.endswith(" --refresh --force"), fix
        assert all(a[3].endswith("run: " + fix) for a in out["actions"]), out["actions"]
        assert out["actions"][1][2] is True                # fatal: the daemon is silent
        assert all("not this install (" in a[3] for a in out["actions"]), out["actions"]   # L7


def rt07_ec3_the_app_reached_through_a_symlinked_parent_is_one_tree():
    with tempfile.TemporaryDirectory(prefix="igorlm-ident-") as tmp:
        real_parent = os.path.join(tmp, "real")
        current = release_app(os.path.join(real_parent, "app"), "0.9.0")
        via = os.path.join(tmp, "via")
        hostlinks.directory(real_parent, via)
        unresolved = os.path.join(via, "app", "current")   # how the units were written
        out = run_probe(tmp, current, shows=shows_for(current, unresolved))
        assert out["repo_root"] == os.path.join(os.path.realpath(real_parent), "app", "current")
        assert kinds(out["actions"]) == [("start", BALANCER), ("start", DAEMON)], out["actions"]


def rt08b_release_source_finds_the_app_of_its_own_root():
    with tempfile.TemporaryDirectory(prefix="igorlm-ident-") as tmp:
        app = os.path.join(tmp, "app")
        current = release_app(app, "0.9.0")
        elsewhere = os.path.join(tmp, "elsewhere")
        saved = os.environ.get(layout.APP_DIR_ENV)
        os.environ[layout.APP_DIR_ENV] = elsewhere
        try:
            for root in (current, os.path.join(app, "versions", "0.9.0"),
                         os.path.realpath(current)):
                got = update_source.ReleaseSource(root).layout.root
                assert layout.same_root(got, app), (root, got)
        finally:
            if saved is None:
                os.environ.pop(layout.APP_DIR_ENV, None)
            else:
                os.environ[layout.APP_DIR_ENV] = saved


# ---- FR-15 on Home: the daemon supplies the advice, home.html picks it per path ----------------
HOME_HTML = os.path.join(ROOT, "igorlm", "settings_panels", "home.html")
JS_VARS = ("INSTALL_FIX", "ABSOLUTE", "DOT_SEGMENT")
JS_PARTS = ("normPath", "samePath", "pathInside", "fixFor", "foreignCheckout",
            "expectedCheckout")


def _js_functions() -> str:
    """home.html's constants and its path and advice functions, verbatim, for node."""
    with open(HOME_HTML, encoding="utf-8") as f:
        src = f.read()
    parts = []
    for name in JS_VARS:
        var = re.search(r"^  var " + name + r" = .*?;", src, re.M)
        assert var, f"home.html has no var {name}"
        parts.append(var.group(0))
    for name in JS_PARTS:
        m = re.search(r"^  function " + name + r"\(.*?^  \}", src, re.M | re.S)
        assert m, f"home.html has no function {name}"
        parts.append(m.group(0))
    return "\n".join(parts)


def _node() -> str | None:
    """A node interpreter that runs here (a version-manager shim may not, under a temp HOME)."""
    for name in ("node", "nodejs"):
        exe = shutil.which(name)
        if exe and subprocess.run([exe, "-e", "0"], capture_output=True,
                                  timeout=30).returncode == 0:
            return exe
    return None


def rt_fr15_home_names_the_install_dependent_fix():
    with tempfile.TemporaryDirectory(prefix="igorlm-ident-") as tmp:
        app = os.path.join(tmp, "app")
        current = release_app(app, "0.9.0")
        checkout = os.path.join(tmp, "IgorLM")
        os.makedirs(os.path.join(checkout, ".git"))
        root = layout.stable_root(current)
        release = {"release_root": root,
                   "release_versions": os.path.join(os.path.dirname(root), layout.VERSIONS),
                   "release": launch.install_fix(root)}
        # the release's own daemon, and a checkout's daemon on a host that has the release
        by_release = dashboard_api.install_advice(current, {})
        by_checkout = dashboard_api.install_advice(checkout, {layout.APP_DIR_ENV: app})
        assert by_release == {**release, "noun": "install"}, by_release
        assert by_checkout == {**release, "noun": "checkout"}, by_checkout
        nothing = dashboard_api.install_advice(checkout,
                                               {layout.APP_DIR_ENV: os.path.join(tmp, "no")})
        assert nothing == {"release_root": None, "release_versions": None, "release": None,
                           "noun": "checkout"}, nothing
        node = _node()
        if node is None:
            raise fx.Skip("no working node here: home.html's functions were not executed")
        got = _run_home_js(node, by_release, by_checkout, root, checkout)
        # fixFor: the release's installer for its root and its versions, INSTALL_FIX otherwise
        assert got["fix:current"] == got["fix:version"] == release["release"], got
        assert got["fix:sibling"] == got["fix:checkout"] == launch.INSTALL_FIX, got
        assert all(got[k] == launch.INSTALL_FIX for k in got if k.endswith("/none")), got
        # the notice (L2): the daemon's noun, and the advice for the page's tree as its last part
        assert got["notice:release-daemon"][0] == ["This IgorLM serves the install at "]
        assert got["notice:release-daemon"][-1] == [launch.INSTALL_FIX, "mono"], got
        assert got["notice:checkout-daemon"][0] == ["This IgorLM serves the checkout at "]
        assert got["notice:checkout-daemon"][-1] == [release["release"], "mono"], got
        assert got["notice:same"] is None, got
        # expectedCheckout (L1): `.` and `..` segments are refused, dots inside a name are not
        assert got["expected:plain"] == root and got["expected:dots-in-name"], got
        assert got["expected:dotdot"] is None and got["expected:dot"] is None, got
        assert got["expected:trailing"] is None, got


def _run_home_js(node: str, by_release: dict, by_checkout: dict, root: str,
                 checkout: str) -> dict:
    """home.html's own functions, run in node over the given advice and paths."""
    paths = {"current": root, "version": os.path.join(by_release["release_versions"], "0.9.0"),
             "sibling": root + "2", "checkout": checkout}
    queries = {"plain": root, "dots-in-name": root + "/..x/.y", "dotdot": root + "/../app2",
               "dot": root + "/./x", "trailing": root + "/.."}
    script = _js_functions() + """
var location = {search: ""}, EXPECTED_CHECKOUT = null, out = {};
var advice = %(adv)s, paths = %(paths)s, queries = %(queries)s;
Object.keys(paths).forEach(function (k) {
  out["fix:" + k] = fixFor(paths[k], {advice: advice});
  out["fix:" + k + "/none"] = fixFor(paths[k], {});
});
EXPECTED_CHECKOUT = %(checkout)s;
out["notice:release-daemon"] = foreignCheckout({repo: %(root)s, advice: %(by_release)s});
EXPECTED_CHECKOUT = %(root)s;
out["notice:checkout-daemon"] = foreignCheckout({repo: %(checkout)s, advice: advice});
out["notice:same"] = foreignCheckout({repo: %(root)s, advice: advice});
Object.keys(queries).forEach(function (k) {
  location.search = "?checkout=" + encodeURIComponent(queries[k]);
  out["expected:" + k] = expectedCheckout();
});
console.log(JSON.stringify(out));
""" % {"adv": json.dumps(by_checkout), "paths": json.dumps(paths),
       "queries": json.dumps(queries), "checkout": json.dumps(checkout),
       "root": json.dumps(root), "by_release": json.dumps(by_release)}
    r = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


if __name__ == "__main__":
    fx.run([rt01_rt04_rt05_the_launcher_and_the_daemon_name_current_however_started,
            rt02_a_release_launcher_starts_its_own_stopped_units,
            rt03_a_daemon_serving_current_is_not_foreign_in_either_spelling,
            rt06_ec2_a_launcher_of_a_version_that_is_not_current_calls_the_units_foreign,
            rt07_ec3_the_app_reached_through_a_symlinked_parent_is_one_tree,
            rt08b_release_source_finds_the_app_of_its_own_root,
            rt_fr15_home_names_the_install_dependent_fix])
