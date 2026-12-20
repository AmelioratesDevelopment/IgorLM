#!/usr/bin/env python3
"""feature_release_updates IT-5 on Windows: the dashboard's Update and Roll back on a release
install, run for real as the detached jobs they are, on a scratch home and app root, offline.

On Linux the run half of IT-5 was done by hand on the laptop (a transient systemd unit gets
the user manager's environment, so it cannot be pointed at a scratch home from a test). On
Windows a detached job inherits its starter's environment (igorlm/hostos/services.py
run_transient), so the whole run can be watched here:

  * IT-5a Update: update_job.Updater.launch() starts `python -I -c ... update` on the RESOLVED
          versions\\0.9.3 interpreter, outside this process; the job downloads 0.9.4 from a
          loopback channel, verifies its signature with the keys of the tree it runs from,
          builds the venv with pip --require-hashes, smoke-tests it with the real modules,
          switches `current` (a junction) while its own python.exe, a file of the OLD version,
          is running, runs the NEW tree's real installer (install.cmd --refresh), and ends
          "updated to 0.9.4 (was 0.9.3)". The dashboard's own reader (Updater.status) says
          "done" from the record and the log;
  * IT-5b Roll back: the same way, with no request to the channel: "rolled back to 0.9.3 (was
          0.9.4)", `current` on 0.9.3 again, every registration still naming <app>\\current;
  * IT-5c a release whose installer fails (it prints a line with a cross mark and exits 1):
          the job switches back by itself and ends "rolled back to 0.9.3: ...", the reader
          says "failed" with that reason, and the cross mark is in the log as UTF-8 (the job
          runs with -I, which ignores PYTHONUTF8: igorlm/release/__main__.py sets the
          encoding itself).

What stands in, and for what: the service manager. The jobs run with IGORLM_SKIP_SERVICES=1,
so the ServiceOps is the manual one: nothing is stopped or started, no scheduled task is
registered and no port is probed (tests/test_release_service_ops.py and
tests/test_hostos_services.py stop, start and read real throwaway tasks). The dependencies
come from this suite's own site-packages, not from PyPI: each release's requirements.lock
names one local wheel, hash-pinned, whose .pth file makes that directory a site directory of
the new venv, so pip, the lock check and the smoke all run for real with no network.
Everything else is the product, unchanged: the Updater, service_control's detached run, the
release client, the layout, the venv builder, the installer.

SAFETY: before anything starts, this process's whole environment becomes
release_install_fixture.installer_env() of a scratch home: HOME, USERPROFILE, APPDATA and
LOCALAPPDATA in the scratch directory, IGORLM_SKIP_SERVICES=1, IGORLM_NO_OPEN=1, unit names
IgorLM-test-..., LM Studio's and the balancer's addresses on closed ports, the system PATH
only. The detached jobs inherit exactly that. The release key is made here and thrown away.
Nothing under the real ~/.claude, ~/.config/igorlm, ~/.local/state/igorlm, ~/.lmstudio or
%LOCALAPPDATA% is read or written, and nothing listens on or connects to ports 1234-1237.

OPT-IN: runs only on Windows with IGORLM_IT_RELEASE=1 (it builds four venvs with pip: two to
four minutes); otherwise it says SKIP and passes. It needs the venv this suite runs in
(cryptography for the test key; its packages are what the release venvs import).

Run: set IGORLM_IT_RELEASE=1 && <venv>\\Scripts\\python.exe tests\\it_release_windows.py
     (IGORLM_IT_KEEP=1 keeps the scratch directory and prints where it is)
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import pathlib
import shutil
import sys
import sysconfig
import tempfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OPT_IN = "IGORLM_IT_RELEASE"
KEEP = "IGORLM_IT_KEEP"
JOB_WAIT_S = 600.0
POLL_S = 0.5
FIRST, SECOND, BROKEN = "0.9.3", "0.9.4", "0.9.5"
CROSS = "\u2717"                  # the installer's mark of a failed step: in no Western code page
STAGED_FAILURE = f"staged failure: this release cannot register (see the {CROSS} line)"
SITE_WHEEL = "igorlm_it_site-0.0.0-py3-none-any.whl"
SITE_DIST = "igorlm_it_site-0.0.0.dist-info"


def site_wheel(sites: tuple[str, ...]) -> bytes:
    """A wheel holding one .pth file that makes each directory of `sites` a site directory
    of the venv it is installed into (module docstring), with the metadata pip asks for."""
    files = {
        "igorlm_it_site.pth": "".join(f"import site; site.addsitedir({p!r})\n" for p in sites),
        f"{SITE_DIST}/METADATA": "Metadata-Version: 2.1\nName: igorlm-it-site\nVersion: 0.0.0\n",
        f"{SITE_DIST}/WHEEL": ("Wheel-Version: 1.0\nGenerator: igorlm-it\n"
                               "Root-Is-Purelib: true\nTag: py3-none-any\n"),
    }
    record = []
    for name, text in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=")
        record.append(f"{name},sha256={digest.decode()},{len(text.encode())}")
    files[f"{SITE_DIST}/RECORD"] = "\n".join([*record, f"{SITE_DIST}/RECORD,,"]) + "\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buf.getvalue()


class Scene:
    """The scratch install, its channel and the dashboard's Updater over it."""

    def __init__(self, tmp: str) -> None:
        import release_install_fixture as rif
        from release_client_fixture import StaticServer
        from release_fixture import MinisignKey
        from igorlm import update_job
        from igorlm.release import layout
        self.rif, self.tmp = rif, tmp
        self.home = os.path.join(tmp, "home")
        self.lay = layout.Layout(os.path.join(tmp, "app"))
        self.chan = os.path.join(tmp, "chan")
        for d in (self.home, self.chan):
            os.makedirs(d)
        self.key = MinisignKey()
        self.srv = StaticServer(self.chan)
        wheel = os.path.join(tmp, SITE_WHEEL)
        sites = tuple(dict.fromkeys((sysconfig.get_path("purelib"),
                                     sysconfig.get_path("platlib"))))
        with open(wheel, "wb") as f:
            f.write(site_wheel(sites))
        with open(wheel, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        self.lock = (f"igorlm-it-site @ {pathlib.Path(wheel).as_uri()} "
                     f"--hash=sha256:{digest}\n").encode()
        self.updater = update_job.Updater()

    def release(self, version: str, extra: dict[str, bytes] | None = None) -> bytes:
        """A release of this work tree's runtime files that names this channel, trusts this
        scene's key and locks the site wheel; `extra` replaces or adds files."""
        files = {"requirements.lock": self.lock,
                 "igorlm/release/keys/it-scratch.pub": self.key.public_text().encode(),
                 **(extra or {})}
        return self.rif.real_release_zip(version, url=self.srv.url + "/", source="static",
                                         extra=files)

    def install_first(self, version: str) -> None:
        """What adopt does: extract, build the venv from the lock, point `current` at it."""
        from igorlm.release import layout, stage, state, venv
        zpath = os.path.join(self.tmp, f"first-{version}.zip")
        with open(zpath, "wb") as f:
            f.write(self.release(version))
        vdir = self.lay.version_dir(version)
        stage.safe_extract(zpath, vdir, prefix=f"igorlm-{version}")
        # from the interpreter this suite's venv was made from: the same Python, so the
        # suite's compiled packages load in it (an update then builds from this venv's base)
        venv.build(vdir, [getattr(sys, "_base_executable", None) or sys.executable])
        venv.smoke(vdir, venv.DEFAULT_SMOKE)
        layout.switch(self.lay, version)
        state.save(self.lay.state_file, state.ReleaseState(current=version))

    def offer(self, version: str, extra: dict[str, bytes] | None = None) -> None:
        from release_client_fixture import publish, write_static
        write_static(self.chan, publish(self.key, version, archive=self.release(version, extra)))

    def run(self, action: str) -> dict:
        """Start `action` as the dashboard does and wait for the job to end; the dashboard's
        own answer about it (update_job.answer)."""
        from igorlm import update_job
        argv = update_job.release_command(self.lay.root, action)
        assert self.updater.claim(), "another run is going"
        try:
            code, reply = self.updater.launch(self.lay.current, False, argv=argv)
        finally:
            self.updater.release()
        assert code == 202, (code, reply)
        deadline = time.monotonic() + JOB_WAIT_S
        while True:
            answer = self.updater.status([])
            if answer["state"] != update_job.RUNNING:
                return answer
            assert time.monotonic() < deadline, f"{action} still runs after {JOB_WAIT_S:g} s"
            time.sleep(POLL_S)

    def log_bytes(self) -> bytes:
        from igorlm import update_job
        with open(update_job.log_path(), "rb") as f:
            return f.read()

    def registered(self) -> dict[str, str | None]:
        """What the installer registered in the scratch home: the pointer and the launcher."""
        from igorlm import ctl_link
        from igorlm.hostos import launchers
        with open(os.path.join(self.home, ".local", "state", "igorlm", "install.json"),
                  encoding="utf-8") as f:
            pointer = json.load(f)["root"]
        return {"pointer": pointer, "link": launchers.link_text(ctl_link.link_path(self.home))}

    def close(self) -> None:
        from igorlm.hostos import links as hostlinks
        self.srv.stop()
        hostlinks.remove(self.lay.current)


def check(scene: Scene) -> None:
    from igorlm import ctl_link
    from igorlm.release import layout, state
    lay = scene.lay
    named = {"pointer": lay.current, "link": ctl_link.target(lay.current)}

    print(f"installing {FIRST} (extract, venv from the lock, smoke) ...")
    scene.install_first(FIRST)

    print(f"IT-5a: Update to {SECOND} as a detached job ...")
    scene.offer(SECOND)
    got = scene.run("update")
    assert got["state"] == "done", got
    assert f"updated to {SECOND} (was {FIRST})" in got["log_tail"], got["log_tail"]
    assert layout.current_version(lay) == SECOND
    known = state.load(lay.state_file)
    assert (known.current, known.previous) == (SECOND, FIRST), known
    assert scene.registered() == named, scene.registered()
    assert os.path.isdir(lay.version_dir(FIRST)), "the previous version was pruned"
    print("  PASS: " + got["log_tail"].splitlines()[-1].strip())

    print(f"IT-5b: Roll back to {FIRST} as a detached job ...")
    asked = len(scene.srv.seen)
    got = scene.run("rollback")
    assert got["state"] == "done", got
    assert f"rolled back to {FIRST} (was {SECOND})" in got["log_tail"], got["log_tail"]
    assert layout.current_version(lay) == FIRST
    assert len(scene.srv.seen) == asked, "the rollback asked the channel"
    assert scene.registered() == named, scene.registered()
    print("  PASS: " + got["log_tail"].splitlines()[-1].strip())

    print(f"IT-5c: Update to {BROKEN}, whose installer fails: the job goes back by itself ...")
    failing = ("import sys\nsys.stdout.reconfigure(encoding='utf-8')\n"
               f"print({'  ' + CROSS + ' ' + STAGED_FAILURE!r})\nsys.exit(1)\n").encode("utf-8")
    scene.offer(BROKEN, {"igorlm/installer.py": failing})
    got = scene.run("update")
    assert got["state"] == "failed", got
    reason = got["failed_reason"] or ""
    assert reason.startswith(f"rolled back to {FIRST}: ") and STAGED_FAILURE in reason, got
    assert layout.current_version(lay) == FIRST
    known = state.load(lay.state_file)
    assert known.current == FIRST, known
    assert scene.registered() == named, scene.registered()
    raw = scene.log_bytes()
    assert STAGED_FAILURE.encode("utf-8") in raw, raw[-600:]
    raw.decode("utf-8")                                   # the whole log is UTF-8
    print("  PASS: " + reason[:110])


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if os.name != "nt":
        print("SKIP it_release_windows: Windows only (tests/it_release_linux.py is the Linux "
              "lifecycle; its IT-5 run was done by hand)")
        return 0
    if os.environ.get(OPT_IN) != "1":
        print(f"SKIP it_release_windows: set {OPT_IN}=1 to run it (two to four minutes)")
        return 0
    sys.path.insert(0, HERE)
    sys.path.insert(0, ROOT)
    import release_install_fixture as rif
    keep = os.environ.get(KEEP) == "1"
    tmp = os.path.realpath(tempfile.mkdtemp(prefix="igorlm-it-release-"))
    home = os.path.join(tmp, "home")
    env = rif.installer_env(home, IGORLM_APP_DIR=os.path.join(tmp, "app"))
    os.environ.clear()
    os.environ.update(env)                # every child and every detached job inherits this
    scene, code = None, 1
    try:
        scene = Scene(tmp)
        check(scene)
        print("it_release_windows: 3/3 passed")
        code = 0
    except Exception as e:                # say it and show the job's log; the scratch goes
        print(f"FAIL it_release_windows: {type(e).__name__}: {e}")
        if scene is not None:
            try:
                print(scene.log_bytes().decode("utf-8", "replace")[-3000:])
            except OSError:
                pass
    finally:
        if scene is not None:
            scene.close()
        if keep:
            print(f"kept: {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
