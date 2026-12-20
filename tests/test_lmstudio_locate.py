#!/usr/bin/env python3
"""Tests for igorlm/lmstudio_locate.py, the LM Studio locator on Linux and Windows
(feature_lmstudio_model_catalog Task 1.3; Windows with feature_cross_platform).

The locator implements the contract functions H1-H8 with the contract's exact names, arguments
and return shapes. LM Studio keeps the same files on both systems; what differs is a table of
names (loc.RULES: the CLI is `lms` or `lms.exe`, and what a terminal appends to a command name).
Every function takes `system`, so EACH system's rules are tested here on whichever system
runs the suite (SYSTEMS), over real temp trees; only what the running system alone can show
(a permission bit, a live process, a real nvidia-smi) is asked of that system. Any other OS
(macOS) gets a clear "not supported on this OS yet" refusal.

Pinned: H1 locate_lmstudio's lms/home/api precedence (IGORLM_LMS, ~/.lmstudio/bin/<cli>,
~/.cache/lm-studio/bin/<cli>, PATH; IGORLM_LMSTUDIO_HOME, two levels above lms, ~/.lmstudio;
IGORLM_LMSTUDIO, else the loopback default), that home is returned without a CLI, and that
the user's home is the env's HOME, else its USERPROFILE; H2's location files (llmster first, a
file naming a missing program skipped, no default location); H3 against this test's own live
process; H4's downloadsFolder rule; H5's nvidia-smi parsing, its "unknown" without nvidia-smi,
and (only when this host has one) a real read; H7's PATH-only lookup with each system's
extensions.

Real temp trees, an injected env/system/home; no executable placed here is ever run, nothing is
mocked, and no real LM Studio home is read.

Run: python3 tests/test_lmstudio_locate.py
"""
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from igorlm import lmstudio_locate as loc  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import procs as hostprocs  # noqa: E402

SYSTEMS = ("Linux", "Windows")                 # every system the locator covers
NATIVE = "Windows" if WINDOWS else "Linux"     # the one running this suite
NVIDIA_ONE = "NVIDIA test GPU, 16303\n"
NVIDIA_TWO = "NVIDIA small GPU, 8192\nNVIDIA big GPU, 24576\n"


def _file(path, text="", mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text if isinstance(text, str) else json.dumps(text))
    os.chmod(path, mode)
    return path


def _env(user, path_dir, **extra):
    return {"HOME": user, "PATH": path_dir, **extra}


def _cli(system):
    """The CLI's file name on `system`."""
    return loc.RULES[system].cli


def _each_system(test):
    """Run `test(system, tmp dir)` once per system, each in a fresh temp tree."""
    for system in SYSTEMS:
        with tempfile.TemporaryDirectory() as d:
            test(system, d)


def _refused(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except loc.UnsupportedOS as e:
        return str(e)
    raise AssertionError(f"{fn.__name__} did not refuse")


# ---- H1 ----------------------------------------------------------------------------------
def t_h1_default_cli_home_and_api():
    def case(system, d):
        user, empty = os.path.join(d, "u"), os.path.join(d, "empty")
        os.makedirs(empty)
        lms = _file(os.path.join(user, ".lmstudio", "bin", _cli(system)), mode=0o755)
        got = loc.locate_lmstudio(env=_env(user, empty), system=system, home=user)
        assert got == {"lms": lms, "home": os.path.join(user, ".lmstudio"),
                       "api": "http://127.0.0.1:1234/v1"}, (system, got)
        # The other system's name for the CLI is not this system's CLI.
        other = next(s for s in SYSTEMS if s != system)
        got = loc.locate_lmstudio(env=_env(user, empty), system=other, home=user)
        assert got["lms"] is None and got["home"] == os.path.join(user, ".lmstudio"), got
    _each_system(case)
    assert (_cli("Linux"), _cli("Windows")) == ("lms", "lms.exe")


def t_h1_precedence_cache_dir_then_path():
    def case(system, d):
        user, bindir = os.path.join(d, "u"), os.path.join(d, "bin")
        on_path = _file(os.path.join(bindir, _cli(system)), mode=0o755)
        got = loc.locate_lmstudio(env=_env(user, bindir), system=system, home=user)
        assert got["lms"] == on_path, (system, got)
        assert got["home"] == d, got                         # two levels above PATH's lms
        cached = _file(os.path.join(user, ".cache", "lm-studio", "bin", _cli(system)),
                       mode=0o755)
        got = loc.locate_lmstudio(env=_env(user, bindir), system=system, home=user)
        assert got["lms"] == cached and got["home"] == os.path.join(user, ".cache", "lm-studio")
        first = _file(os.path.join(user, ".lmstudio", "bin", _cli(system)), mode=0o755)
        got = loc.locate_lmstudio(env=_env(user, bindir), system=system, home=user)
        assert got["lms"] == first
        if hostfiles.MODES_ENFORCED:
            # A file without the exec bit is not a CLI (where the system has such a bit).
            os.chmod(first, 0o644)
            got = loc.locate_lmstudio(env=_env(user, bindir), system=system, home=user)
            assert got["lms"] == cached
    _each_system(case)


def t_h1_env_overrides_are_authoritative():
    def case(system, d):
        user, empty = os.path.join(d, "u"), os.path.join(d, "empty")
        os.makedirs(empty)
        _file(os.path.join(user, ".lmstudio", "bin", _cli(system)), mode=0o755)
        mine = _file(os.path.join(d, "custom", "bin", "my-lms"), mode=0o755)   # any name
        env = _env(user, empty, IGORLM_LMS=mine)
        got = loc.locate_lmstudio(env=env, system=system, home=user)
        assert got["lms"] == mine and got["home"] == os.path.join(d, "custom"), got
        # IGORLM_LMS naming a missing file: no CLI, never another binary in its place.
        env = _env(user, empty, IGORLM_LMS=os.path.join(d, "absent"),
                   IGORLM_LMSTUDIO_HOME=os.path.join(d, "lmhome"),
                   IGORLM_LMSTUDIO="http://127.0.0.1:9/v1")
        got = loc.locate_lmstudio(env=env, system=system, home=user)
        assert got == {"lms": None, "home": os.path.join(d, "lmhome"),
                       "api": "http://127.0.0.1:9/v1"}, got
    _each_system(case)


def t_h1_home_is_returned_without_a_cli():
    def case(system, d):
        user, empty = os.path.join(d, "u"), os.path.join(d, "empty")
        os.makedirs(empty)
        got = loc.locate_lmstudio(env=_env(user, empty), system=system, home=user)
        assert got["lms"] is None and got["home"] == os.path.join(user, ".lmstudio"), got
        # home defaults to the env's HOME.
        got = loc.locate_lmstudio(env=_env(user, empty), system=system)
        assert got["home"] == os.path.join(user, ".lmstudio"), got
        # Windows sets USERPROFILE, not HOME: it is the home where HOME is absent, and HOME
        # (what a Git Bash session sets) wins where both are.
        profile = os.path.join(d, "profile")
        lms = _file(os.path.join(profile, ".lmstudio", "bin", _cli(system)), mode=0o755)
        got = loc.locate_lmstudio(env={"USERPROFILE": profile, "PATH": empty}, system=system)
        assert (got["lms"], got["home"]) == (lms, os.path.join(profile, ".lmstudio")), got
        got = loc.locate_lmstudio(env={"HOME": user, "USERPROFILE": profile, "PATH": empty},
                                  system=system)
        assert got["home"] == os.path.join(user, ".lmstudio"), got
    _each_system(case)


# ---- H2 ----------------------------------------------------------------------------------
def t_h2_location_files_llmster_first():
    def case(system, lms_home):
        assert loc.lmstudio_installs(lms_home, system=system) == []   # no default location
        app = _file(os.path.join(lms_home, "apps", "LM-Studio.AppImage"), mode=0o755)
        daemon = _file(os.path.join(lms_home, "apps", "llmster"), mode=0o755)
        _file(os.path.join(lms_home, ".internal", "app-install-location.json"),
              {"path": app, "argv": [app, "--no-sandbox"]})
        _file(os.path.join(lms_home, ".internal", "llmster-install-location.json"),
              {"path": daemon})
        got = loc.lmstudio_installs(lms_home, system=system)
        assert [(i["kind"], i["path"]) for i in got] == \
            [("llmster", daemon), ("desktop-app", app)], got
        assert got[1]["argv"] == [app, "--no-sandbox"] and got[0]["argv"] == [daemon]
        assert set(got[0]) == {"kind", "path", "argv", "cwd"}
        os.remove(daemon)                                  # a file naming a missing program
        got = loc.lmstudio_installs(lms_home, system=system)
        assert [i["kind"] for i in got] == ["desktop-app"], got
        _file(os.path.join(lms_home, ".internal", "app-install-location.json"), "{corrupt")
        assert loc.lmstudio_installs(lms_home, system=system) == []
    _each_system(case)


def t_h2_the_windows_location_file_as_lm_studio_writes_it():
    """The file LM Studio 0.3.39 wrote on a Windows 11 machine (2026-12-19), keys and argv as
    they were; only the folders are this test's own. The same reader reads it."""
    with tempfile.TemporaryDirectory() as d:
        lms_home = os.path.join(d, ".lmstudio")
        app = _file(os.path.join(d, "Program Files", "LM Studio", "LM Studio.exe"), mode=0o755)
        cwd = os.path.join(d, "System32")
        os.makedirs(cwd)
        _file(os.path.join(lms_home, ".internal", "app-install-location.json"),
              {"path": app, "argv": [app, "--run-as-service"], "cwd": cwd})
        got = loc.lmstudio_installs(lms_home, system="Windows")
        assert got == [{"kind": "desktop-app", "path": app, "argv": [app, "--run-as-service"],
                        "cwd": cwd}], got


# ---- H3 ----------------------------------------------------------------------------------
def t_h3_process_running_against_this_live_process():
    me = hostprocs.exe(os.getpid())            # the program this very process runs
    assert me and loc.process_running([me]) is True
    with tempfile.TemporaryDirectory() as d:
        idle = _file(os.path.join(d, "never-started"), mode=0o755)
        assert loc.process_running([idle]) is False
        assert loc.process_running([idle, me]) is True
    assert loc.process_running([]) is False


# ---- H4 ----------------------------------------------------------------------------------
def t_h4_models_dir_downloads_folder_rule():
    with tempfile.TemporaryDirectory() as lms_home:
        default = os.path.join(lms_home, "models")
        assert loc.models_dir(lms_home) == default                   # no settings.json
        custom = os.path.join(lms_home, "My Models")
        os.makedirs(custom)
        settings = os.path.join(lms_home, "settings.json")
        _file(settings, {"downloadsFolder": custom, "other": 1})
        assert loc.models_dir(lms_home) == custom
        _file(settings, {"downloadsFolder": os.path.join(lms_home, "gone")})
        assert loc.models_dir(lms_home) == default                   # not an existing dir
        for junk in ("{", "[]", '{"downloadsFolder": 7}'):
            _file(settings, junk)
            assert loc.models_dir(lms_home) == default, junk


# ---- H5 ----------------------------------------------------------------------------------
def t_h5_parse_nvidia_smi():
    assert loc.parse_nvidia_smi(NVIDIA_ONE) == {"kind": "cuda", "vram_mib": 16303,
                                                "unified_mib": None, "gpu": "NVIDIA test GPU"}
    got = loc.parse_nvidia_smi(NVIDIA_TWO)                          # the largest card decides
    assert (got["vram_mib"], got["gpu"]) == (24576, "NVIDIA big GPU"), got
    for junk in ("", "garbage", "NVIDIA, [N/A]\n", "No devices were found\n"):
        assert loc.parse_nvidia_smi(junk) is None, junk


def t_h5_no_nvidia_smi_is_unknown():
    def case(system, d):
        got = loc.accelerator(env={"PATH": d}, system=system)
        assert got == {"kind": "unknown", "vram_mib": None, "unified_mib": None, "gpu": None}
    _each_system(case)


def t_h5_real_nvidia_smi_when_this_host_has_one():
    # Read-only `nvidia-smi --query-gpu`, through the default bounded runner. Skipped where
    # there is no NVIDIA driver.
    if shutil.which("nvidia-smi") is None:
        print("   (no nvidia-smi on this host: the real read is skipped)")
        return
    got = loc.accelerator(env={"PATH": os.environ.get("PATH", "")}, system=NATIVE)
    assert got["kind"] == "cuda" and got["vram_mib"] > 0 and got["gpu"], got


def t_h5_igorlm_nvidia_smi_is_authoritative():
    # Phase 2: IGORLM_NVIDIA_SMI (the daemon's own override, server.NVIDIA_SMI) names the
    # tool. A missing file means "unknown", never a fall back to PATH: a test that points it at
    # nothing gets no GPU read even on a host that has nvidia-smi on PATH.
    with tempfile.TemporaryDirectory() as d:
        real_path = os.environ.get("PATH", "")
        got = loc.accelerator(env={"PATH": real_path,
                                   "IGORLM_NVIDIA_SMI": os.path.join(d, "nvidia-smi")},
                              system=NATIVE)
        assert got == dict(loc.UNKNOWN_ACCELERATOR), got
        exe = shutil.which("nvidia-smi")
        if exe is None:
            print("   (no nvidia-smi on this host: the real read through the override is skipped)")
            return
        got = loc.accelerator(env={"PATH": d, "IGORLM_NVIDIA_SMI": exe}, system=NATIVE)
        assert got["kind"] == "cuda" and got["vram_mib"] > 0, got
        # A bare name is looked up on PATH, as server.NVIDIA_SMI's subprocess call does.
        got = loc.accelerator(env={"PATH": real_path, "IGORLM_NVIDIA_SMI": "nvidia-smi"},
                              system=NATIVE)
        assert got["kind"] == "cuda", got
        got = loc.accelerator(env={"PATH": d, "IGORLM_NVIDIA_SMI": "nvidia-smi"},
                              system=NATIVE)
        assert got == dict(loc.UNKNOWN_ACCELERATOR), "a bare name not on PATH is unknown"


# ---- other OSes: a clear refusal ---------------------------------------------------------
def t_other_oses_are_refused_clearly():
    assert set(loc.SUPPORTED_SYSTEMS) == set(SYSTEMS), loc.SUPPORTED_SYSTEMS
    with tempfile.TemporaryDirectory() as d:
        for system in ("Darwin", "FreeBSD"):
            for fn, args, kw in ((loc.locate_lmstudio, (), {"env": {"HOME": d}, "home": d}),
                                 (loc.lmstudio_installs, (d,), {}),
                                 (loc.accelerator, (), {"env": {"PATH": d}}),
                                 (loc.cli_on_path, (), {"env": {"PATH": d}})):
                text = _refused(fn, *args, system=system, **kw)
                assert system in text and "not supported on this OS yet" in text, text
                assert "Linux and Windows" in text, text


# ---- H7, H8 (feature_lmstudio_setup_assistant T-S10) -----------------------------------------
def t_s10_h7_cli_on_path():
    def case(system, d):
        with_cli, without = os.path.join(d, "with"), os.path.join(d, "without")
        os.makedirs(without)
        lms = _file(os.path.join(with_cli, _cli(system)), "#!/bin/sh\n", 0o755)
        assert loc.cli_on_path(env={"PATH": with_cli}, system=system) == lms
        assert loc.cli_on_path(env={"PATH": without}, system=system) is None
        both = without + os.pathsep + with_cli
        assert loc.cli_on_path(env={"PATH": both}, system=system) == lms
        if system == NATIVE:
            assert loc.cli_on_path(env={"PATH": both}) == lms, "this machine's own rules"
        if hostfiles.MODES_ENFORCED:
            _file(os.path.join(without, _cli(system)), "not executable", 0o644)
            assert loc.cli_on_path(env={"PATH": without}, system=system) is None
        assert loc.cli_on_path(env={}, system=system) is None, "no PATH is no CLI, not cwd"
        # An empty PATH entry is the current directory to a shell: it never counts here.
        here = os.getcwd()
        os.chdir(with_cli)
        try:
            assert loc.cli_on_path(env={"PATH": os.pathsep + without}, system=system) is None
        finally:
            os.chdir(here)
    _each_system(case)


def t_s10_h7_each_system_appends_its_own_extensions():
    with tempfile.TemporaryDirectory() as d:
        # A bare `lms` file is Linux's CLI and is nothing a Windows terminal would run.
        bare = _file(os.path.join(d, "bare", "lms"), "", 0o755)
        assert loc.cli_on_path(env={"PATH": os.path.dirname(bare)}, system="Linux") == bare
        assert loc.cli_on_path(env={"PATH": os.path.dirname(bare)}, system="Windows") is None
        # Windows tries its extensions in order; Linux appends none.
        both = os.path.join(d, "both")
        cmd = _file(os.path.join(both, "lms.cmd"), "", 0o755)
        assert loc.cli_on_path(env={"PATH": both}, system="Windows") == cmd
        exe = _file(os.path.join(both, "lms.exe"), "", 0o755)
        assert loc.cli_on_path(env={"PATH": both}, system="Windows") == exe, ".exe before .cmd"
        assert loc.cli_on_path(env={"PATH": both}, system="Linux") is None
        # The env's own PATHEXT replaces the default list.
        only_cmd = {"PATH": both, "PATHEXT": ".CMD"}
        assert loc.cli_on_path(env=only_cmd, system="Windows") == cmd, only_cmd
        assert loc.cli_on_path(env=only_cmd, system="Linux") is None


def t_s10_h8_disk_free_mib():
    with tempfile.TemporaryDirectory() as d:
        free = loc.disk_free_mib(d)
        assert isinstance(free, int) and not isinstance(free, bool) and free > 0, free
        assert loc.disk_free_mib(os.path.join(d, "missing", "dir")) is None
    assert loc.disk_free_mib(None) is None
    assert loc.disk_free_mib("") is None


TESTS = [t_h1_default_cli_home_and_api, t_h1_precedence_cache_dir_then_path,
         t_h1_env_overrides_are_authoritative, t_h1_home_is_returned_without_a_cli,
         t_h2_location_files_llmster_first,
         t_h2_the_windows_location_file_as_lm_studio_writes_it,
         t_h3_process_running_against_this_live_process,
         t_h4_models_dir_downloads_folder_rule, t_h5_parse_nvidia_smi,
         t_h5_no_nvidia_smi_is_unknown, t_h5_real_nvidia_smi_when_this_host_has_one,
         t_h5_igorlm_nvidia_smi_is_authoritative, t_other_oses_are_refused_clearly,
         t_s10_h7_cli_on_path, t_s10_h7_each_system_appends_its_own_extensions,
         t_s10_h8_disk_free_mib]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
