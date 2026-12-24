#!/usr/bin/env python3
"""Tests for igorlm/lmstudio_app.py: LM Studio's install kind and version (plan
feature_lmstudio_management, Phase 1 Task 1.3: T-15, T-16, and Task 1.3's restart_needed(),
T-18's pure half).

Phase 0 (V-2) has not run, so three premises are unverified, and each must degrade to "not
known" rather than guess: who owns /opt/LM-Studio, which dpkg package (if any) owns the app,
and which file states the app's version (the plan's candidate resources/app/package.json).
These tests pin that degradation as well as the reading itself.

bug_bench_lmstudio_version_null RT-L1/RT-L2 (FR-6, NFR-5): llmster's version is its install
folder's name (<lms home>/llmster/<version>/llmster), and any other layout gives None.

Windows (the `win_` tests, which run on Linux too: install_kind() is pure over AppFacts, and
`system` selects the row): a folder the system's administrators own and this user may not
write is an install for every user (`desktop-system`: Windows keeps no package record to ask),
a folder this user may write is `desktop-other` as on Linux, and another user's folder stays
`unknown`. facts_for() reads the owner and the write access through igorlm.hostos.paths on
both systems, and app_version() falls back to the version the program file itself states.

HERMETIC: install facts are plain values; the version file and dpkg's info directory are temp
trees. The one real machine fact read is the operating system's own folder (who owns it),
never LM Studio's. No test double, no dpkg, no /proc. Stdlib only.

Run: python3 tests/test_lmstudio_app.py (from the repo root)
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
sys.path.insert(0, ROOT)
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import paths as hostpaths  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402
try:
    from igorlm import lmstudio_app as la  # noqa: E402
except ImportError as _exc:                    # the red phase: every test fails on its own
    print(f"lmstudio_app not importable: {_exc}")
    la = None

APP = "/opt/LM-Studio/lm-studio"               # the laptop's app-install-location.json path
ME = 1000
# The Windows machine's facts (2026-12-19): the app, this user's SID shape and the group that
# owns C:\Program Files\LM Studio.
WIN_APP = "C:\\Program Files\\LM Studio\\LM Studio.exe"
WIN_ME = "S-1-5-21-1111111111-2222222222-3333333333-1001"
WIN_ADMINS, WIN_ADMINS_TEXT = "S-1-5-32-544", "BUILTIN\\Administrators"
# Where the operating system itself is installed: the administrator's, on every machine.
SYSTEM_FOLDER = os.environ.get("SystemRoot", "C:\\Windows") if WINDOWS else "/usr/bin"


def _app(path=APP):
    return {"kind": "desktop-app", "path": path, "argv": [path], "cwd": os.path.dirname(path)}


def _llmster(path="/u/.lmstudio/llmster/llmster"):
    return {"kind": "llmster", "path": path, "argv": [path], "cwd": os.path.dirname(path)}


def _facts(installs, owner=0, writable=False, package=None, system="linux"):
    return la.AppFacts(installs=installs, system=system, uid=ME, owner_uid=owner,
                       writable=writable, package=package, owner_admin=owner == 0)


def _win_facts(installs, owner=WIN_ADMINS, writable=False, text=WIN_ADMINS_TEXT):
    return la.AppFacts(installs=installs, system="windows", uid=WIN_ME, owner_uid=owner,
                       writable=writable, package=None, owner_admin=owner == WIN_ADMINS,
                       owner_text=text)


def t15_install_kind_over_each_set_of_facts():
    """T-15 (FR-9): llmster file, /opt root-owned + dpkg owner, AppImage path, user-writable
    dir, nothing; and the unverified-premise cases degrade to unknown with a reason."""
    with open(os.path.join(FIXTURES, "lmstudio_mgmt", "app_facts.json")) as f:
        laptop = dict(json.load(f)["app_install_location"], kind="desktop-app")
    k = la.install_kind
    assert k(_facts([_llmster(), _app()])).kind == la.LLMSTER, "lms prefers llmster: first wins"
    deb = k(_facts([laptop], owner=0, writable=False, package="lm-studio"))
    assert deb.kind == la.DESKTOP_DEB and "lm-studio" in deb.reason, deb
    assert deb.path == APP
    assert k(_facts([_app("/u/Apps/LM-Studio-0.4.28-x64.AppImage")],
                    owner=ME, writable=True)).kind == la.DESKTOP_APPIMAGE
    assert k(_facts([_app("/u/lmstudio/lm-studio")], owner=ME, writable=True)).kind == \
        la.DESKTOP_OTHER
    nothing = k(_facts([]))
    assert nothing.kind == la.UNKNOWN and "not installed" in nothing.reason, nothing
    # Unverified premises (Phase 0 V-2): never a guess.
    no_pkg = k(_facts([laptop], owner=0, writable=False, package=None))
    assert no_pkg.kind == la.UNKNOWN and "package" in no_pkg.reason, no_pkg
    unread = k(_facts([laptop], owner=None, writable=None))
    assert unread.kind == la.UNKNOWN and "owner" in unread.reason, unread
    other_user = k(_facts([laptop], owner=1001, writable=False))
    assert other_user.kind == la.UNKNOWN and "1001" in other_user.reason, other_user
    # The macOS row is a draft (feature_cross_platform): marked unverified.
    assert k(_facts([_llmster()])).verified is True
    assert k(_facts([_app("/Applications/LM Studio.app/Contents/MacOS/LM Studio")],
                    owner=ME, writable=True, system="darwin")).verified is False


def win_15_install_kind_on_windows():
    """The Windows row, measured on a real machine (the module docstring): an install for
    every user, an install for one user, and the cases that stay not known. Pure, so it runs
    on Linux too."""
    k = la.install_kind
    everyone = k(_win_facts([_app(WIN_APP)]))
    assert everyone.kind == la.DESKTOP_SYSTEM and everyone.verified is True, everyone
    assert everyone.path == WIN_APP and WIN_ADMINS_TEXT in everyone.reason, everyone
    assert "every user" in everyone.reason and "dpkg" not in everyone.reason, everyone
    assert la.DESKTOP_SYSTEM in la.DESKTOP_KINDS, "its version is read as any desktop app's"
    per_user = "C:\\Users\\u\\AppData\\Local\\Programs\\LM Studio\\LM Studio.exe"
    for owner in (WIN_ME, WIN_ADMINS):         # that folder's owner does not matter: it is yours
        mine = k(_win_facts([_app(per_user)], owner=owner, writable=True))
        assert mine.kind == la.DESKTOP_OTHER, mine
    stranger = k(_win_facts([_app(WIN_APP)], owner="S-1-5-21-9-9-9-1002", text="PC\\other"))
    assert stranger.kind == la.UNKNOWN and "PC\\other" in stranger.reason, stranger
    unread = k(_win_facts([_app(WIN_APP)], owner=None, writable=None, text=None))
    assert unread.kind == la.UNKNOWN and "owner" in unread.reason, unread
    assert k(_win_facts([_llmster(), _app(WIN_APP)])).kind == la.LLMSTER
    assert k(_win_facts([])).kind == la.UNKNOWN
    # Linux keeps its rule: root's folder without a package record is not known, never this.
    assert k(_facts([_app()], owner=0, writable=False)).kind == la.UNKNOWN


def t15b_facts_for_reads_owner_writability_and_dpkg_from_real_trees():
    """facts_for() (the I/O half) over temp trees; dpkg_owner() reads dpkg's own *.list files
    (what `dpkg -S` reads), so nothing is run."""
    with tempfile.TemporaryDirectory() as d:
        app_dir = os.path.join(d, "LM-Studio")
        os.makedirs(app_dir)
        exe = os.path.join(app_dir, "lm-studio")
        open(exe, "w").close()
        info = os.path.join(d, "dpkg-info")
        os.makedirs(info)
        with open(os.path.join(info, "lm-studio.list"), "w") as f:
            f.write(f"/.\n{app_dir}\n{exe}\n")
        with open(os.path.join(info, "bash.list"), "w") as f:
            f.write("/.\n/usr/bin/bash\n")
        assert la.dpkg_owner(exe, info) == "lm-studio"
        assert la.dpkg_owner("/usr/bin/zsh", info) is None
        assert la.dpkg_owner(exe, os.path.join(d, "no-such-dir")) is None
        f = la.facts_for([_app(exe)], "linux", dpkg_info=info)
        assert f.owner_uid is not None and f.owner_uid == hostpaths.owner(app_dir), f
        assert f.uid == hostprocs.me() and f.writable is True and f.owner_text, f
        assert f.package is None, "a folder you own needs no package lookup"
        assert la.install_kind(f).kind == la.DESKTOP_OTHER
        # The system's own folder (read only: its owner and whether we may write) with a name
        # a temp dpkg list names: the administrator's, and no place this user writes.
        rooted = os.path.join(SYSTEM_FOLDER, "lm-studio-igorlm-test-not-installed")
        with open(os.path.join(info, "lm-studio.list"), "a") as fl:
            fl.write(rooted + "\n")
        r = la.facts_for([_app(rooted)], "linux", dpkg_info=info)
        assert r.owner_admin is True, r
        if hostpaths.writable(SYSTEM_FOLDER) is False:
            assert (r.writable, r.package) == (False, "lm-studio"), r
            assert la.install_kind(r).kind == la.DESKTOP_DEB
            # The Windows row asks no package record: the owner alone decides.
            w = la.facts_for([_app(rooted)], "windows", dpkg_info=info)
            assert (w.owner_admin, w.writable, w.package) == (True, False, None), w
            assert la.install_kind(w).kind == la.DESKTOP_SYSTEM
        assert la.facts_for([], "linux").owner_uid is None
        gone = la.facts_for([_app(os.path.join(d, "no-such", "lm-studio"))], "linux")
        assert gone.owner_uid is None and la.install_kind(gone).kind == la.UNKNOWN


def t16_app_version_from_the_version_file_or_none():
    """T-16 (FR-9): the candidate file (resources/app/package.json beside the exe) gives the
    version with its source named; a missing or corrupt file, or a llmster install, gives
    None: the version is not known (Phase 0 V-2 confirms which file states it)."""
    with tempfile.TemporaryDirectory() as d:
        app_dir = os.path.join(d, "LM-Studio")
        res = os.path.join(app_dir, "resources", "app")
        os.makedirs(res)
        exe = os.path.join(app_dir, "lm-studio")
        kind = la.Kind(la.DESKTOP_OTHER, exe, "", True)
        assert la.app_version(kind) is None, "no file: not known"
        pkg = os.path.join(res, "package.json")
        with open(pkg, "w") as f:
            json.dump({"name": "lm-studio", "version": "0.4.28"}, f)
        v = la.app_version(kind)
        assert v.version == "0.4.28" and v.source == pkg and v.confirmed is False, v
        with open(pkg, "w") as f:
            f.write("{not json")
        assert la.app_version(kind) is None
        with open(pkg, "w") as f:
            json.dump({"version": "latest"}, f)
        assert la.app_version(kind) is None, "a version that is not one is not shown"
        assert la.app_version(la.Kind(la.LLMSTER, "/u/x/llmster", "", True)) is None
        assert la.app_version(la.Kind(la.UNKNOWN, None, "", True)) is None


def win_16_app_version_falls_back_to_what_the_program_file_states():
    """Where the version file is missing, the program file's own statement answers
    (hostos.paths.program_version): a Windows program's version resource, nothing on Linux.
    The program here is the interpreter running this test, a real program file with no
    resources/app/package.json beside it; the file, when present, still comes first."""
    exe = hostprocs.exe(os.getpid())
    stated = hostpaths.program_version(exe)
    want = stated if stated and la._VERSION.fullmatch(stated) else None
    for kind_name in (la.DESKTOP_SYSTEM, la.DESKTOP_OTHER):
        got = la.app_version(la.Kind(kind_name, exe, "", True), system="windows")
        assert (got.version if got else None) == want, (got, stated)
        if got:
            assert got.source == exe and got.confirmed is False, got
    if WINDOWS:
        assert want and want.startswith(f"{sys.version_info.major}."), (stated, want)
    else:
        assert want is None, "a Linux program file states no version"
    assert la.app_version(la.Kind(la.UNKNOWN, exe, "", True), system="windows") is None


def win_17_the_lm_studio_card_words_an_install_for_every_user():
    """The LM Studio card (lmstudio_manage.version_card) for the Windows machine's install: its
    own words for the kind, the in-app updater as the way to update (never a package
    command), and the version with the program file as its source."""
    from igorlm import lmstudio_manage as lm
    kind = la.install_kind(_win_facts([_app(WIN_APP)]))
    card = lm.version_card(kind, la.AppVersion("0.3.39", WIN_APP), None)
    assert card["kind"] == la.DESKTOP_SYSTEM and "every user" in card["kind_text"], card
    assert card["kind_text"] != card["kind"], "the kind has its own words"
    assert (card["app_files"], card["source"], card["package_record"]) == \
        ("0.3.39", WIN_APP, None), card
    text = "\n".join(card["guidance"])
    assert "in-app updater" in text and lm.DOWNLOAD_PAGE in text, text
    assert "sudo" not in text and ".deb" not in text and "not recognised" not in text, text


def t18_restart_needed_when_the_running_exe_was_replaced_or_the_version_moved():
    """Task 1.3 / T-18 (FR-11, pure half): an exe link ending " (deleted)", or a changed
    on-disk version, means the running app is not the installed one."""
    rn = la.restart_needed
    assert rn([APP + " (deleted)", "/usr/bin/bash"], APP) is True
    assert rn([APP, "/usr/bin/bash"], APP) is False
    assert rn([], APP) is False
    assert rn(["/other/lm-studio (deleted)"], APP) is False, "another binary's replacement"
    assert rn([APP], APP, running_version="0.4.27", disk_version="0.4.28") is True
    assert rn([APP], APP, running_version="0.4.28", disk_version="0.4.28") is False
    assert rn([APP], APP, running_version=None, disk_version="0.4.28") is False
    assert rn([APP + " (deleted)"], None) is False


def t_d_p0_1_dpkg_version_reads_the_package_record():
    """D-P0-1: dpkg's own record of the package version (/var/lib/dpkg/status), read-only;
    the laptop's package lm-studio 0.4.20+1 (V-2)."""
    with tempfile.TemporaryDirectory() as d:
        status = os.path.join(d, "status")
        with open(status, "w") as f:
            f.write("Package: bash\nStatus: install ok installed\nVersion: 5.2\n\n"
                    "Package: lm-studio\nStatus: install ok installed\nArchitecture: amd64\n"
                    "Version: 0.4.20+1\nDescription: x\n\n")
        assert la.dpkg_version("lm-studio", status) == "0.4.20+1"
        assert la.dpkg_version("bash", status) == "5.2"
        assert la.dpkg_version("zsh", status) is None
        assert la.dpkg_version("lm-studio", os.path.join(d, "none")) is None
        assert la.dpkg_version(None, status) is None


def rt_l1_llmster_states_its_version_in_its_install_folder():
    """bug_bench_lmstudio_version_null RT-L1 (FR-6): llmster's version is the name of the
    install folder its location file names (maintainer server:
    ~/.lmstudio/llmster/0.0.20-1/llmster). Pure: the path alone, no file read, nothing run."""
    v = la.app_version(la.Kind(la.LLMSTER, "/h/.lmstudio/llmster/0.0.20-1/llmster", "", True))
    assert v is not None and v.version == "0.0.20-1", v
    assert v.source == "/h/.lmstudio/llmster/0.0.20-1" and v.confirmed is False, v


def rt_l2_any_other_llmster_layout_is_never_a_guess():
    """RT-L2 (NFR-5): another layout, or a folder name that is not a version, gives None."""
    for path in ("/u/x/llmster", _llmster()["path"], "/u/.lmstudio/llmster/latest/llmster",
                 "/u/.lmstudio/other/0.0.20-1/llmster", "/u/.lmstudio/llmster/0.0.20-1/node"):
        assert la.app_version(la.Kind(la.LLMSTER, path, "", True)) is None, path
    assert la.app_version(la.Kind(la.LLMSTER, None, "", True)) is None


TESTS = [t15_install_kind_over_each_set_of_facts, win_15_install_kind_on_windows,
         t15b_facts_for_reads_owner_writability_and_dpkg_from_real_trees,
         t16_app_version_from_the_version_file_or_none,
         win_16_app_version_falls_back_to_what_the_program_file_states,
         win_17_the_lm_studio_card_words_an_install_for_every_user,
         t18_restart_needed_when_the_running_exe_was_replaced_or_the_version_moved,
         t_d_p0_1_dpkg_version_reads_the_package_record,
         rt_l1_llmster_states_its_version_in_its_install_folder,
         rt_l2_any_other_llmster_layout_is_never_a_guess]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                           # report every failure, keep going
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
