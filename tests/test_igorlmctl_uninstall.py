#!/usr/bin/env python3
"""`igorlmctl uninstall [--all | --keep] [--yes]`: the plain uninstall that leaves IgorLM's own
files on purpose, and the clean one (`--all`) that leaves nothing of IgorLM on the machine.

Every case runs the real command through this system's launcher (tests/ctl_fixture.py) in a
throwaway home, with nobody at a terminal (stdin is the null device), the services switched off
(IGORLM_SKIP_SERVICES=1), nothing opened on the desktop, and on Windows the user's own PATH
a registry key of this suite's (IGORLM_PATH_KEY, under HKCU\\Software\\IgorLM-test-..., deleted
again in a `finally`). The two cases that remove the tree they run from run a throwaway COPY
of the command (ctl_fixture.deploy into a temp directory) with IGORLM_KEEP_TREE=0: this
checkout is never what `--all --yes` is pointed at with that switch off.

Pinned:

  * U1   plain `uninstall`, nobody at a terminal: the registrations go as before, the classic
         "left in place on purpose" list is printed, and nothing of the state, the config, the
         CLAUDE.md block or ~/.local/bin is removed;
  * U2   `uninstall --all` with nobody at a terminal and no --yes: it lists what is left, says
         "--all needs a yes", and removes nothing more;
  * U3   `uninstall --all --yes`: removes ~/.local/state/igorlm, ~/.config/igorlm and IgorLM's
         block of ~/.claude/CLAUDE.md (the user's other text stays byte for byte), and an
         empty ~/.local/bin; names LM Studio as staying; exit 0;
  * U4   a CLAUDE.md that held only the block is removed;
  * U5   a ~/.local/bin that still holds another file stays (and so does its PATH entry);
  * U6   (Windows) the user's own PATH, a REG_EXPAND_SZ value with two other entries and
         ~/.local/bin: afterwards only that entry is gone and the kind is unchanged; (Linux)
         the empty folder is removed and there is no setting to touch;
  * U7   a tree that holds .git/igorlm-fetched is removed after the command ends, by a
         detached helper (IGORLM_KEEP_TREE=0); the same with IGORLM_KEEP_TREE=1 stays;
  * U8   the same tree WITHOUT the mark stays, and is named "your own copy of the code";
  * U9   `--keep` never asks and keeps; with --all it is refused, and so is any other word
         (exit 2, the message refuse() gives, nothing changed);
  * U10  --all --yes twice: the second run finds nothing to remove and says so, exit 0.

MOCKING (RULE 5): none. Real processes, real files, a real (throwaway) registry key.

Run: python tests/test_igorlmctl_uninstall.py
"""
from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
import ctl_fixture  # noqa: E402

ROOT = ctl_fixture.ROOT
from igorlm import claude_config  # noqa: E402
from igorlm import ctl as igorlmctl  # noqa: E402
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import install as hostinstall  # noqa: E402

SWEEP_WAIT = igorlmctl.SWEEP_DELAY_S + 2.0
DOCTRINE = os.path.join(ROOT, "docs", "claude-instructions.md")
MARK = igorlmctl.FETCHED_MARK
BEFORE = b"# My own notes\n\nAlways answer in French.\n\n"
AFTER = b"\n## Another section\nKeep it short.\n"


# ---- fixtures -------------------------------------------------------------------------------
def in_tmp(test: Callable[[str], None]) -> Callable[[], None]:
    """Run `test(tmp)` in a fresh temp dir (one spelling of its path); keeps the test's name.
    The process that removes a tree after the command ends has this directory's temp folder
    as its working directory and may still be ending when the case does (Windows then
    refuses to remove that folder): what cannot be removed at once is left to the system."""
    def wrapper() -> None:
        with tempfile.TemporaryDirectory(prefix="igorlm-uninstall-",
                                         ignore_cleanup_errors=True) as tmp:
            test(os.path.realpath(tmp))
    wrapper.__name__ = test.__name__
    return wrapper


def put(path: str, data: bytes = b"x\n") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


class Home:
    """A throwaway home with what an installed IgorLM leaves in it, and a tree to run from."""

    def __init__(self, tmp: str, name: str = "IgorLM", mark: bool = False,
                 git: bool = False) -> None:
        self.tmp = tmp
        self.home = os.path.join(tmp, "home")
        self.tmpdir = os.path.join(tmp, "tmpdir")
        os.makedirs(self.tmpdir)
        self.root = os.path.join(tmp, name)             # the tree the command runs from
        self.tree = ctl_fixture.deploy(self.root)       # its launcher
        if mark:
            put(os.path.join(self.root, *MARK), b"fetched\n")
        elif git:
            os.makedirs(os.path.join(self.root, ".git"))
        self.state = os.path.join(self.home, ".local", "state", "igorlm")
        self.config = os.path.join(self.home, ".config", "igorlm")
        self.doc = os.path.join(self.home, ".claude", "CLAUDE.md")
        self.bin = os.path.join(self.home, ".local", "bin")
        self.key = rf"Software\IgorLM-test-uninstall-{secrets.token_hex(4)}\Environment"
        put(os.path.join(self.state, "savings.jsonl"), b'{"saved": 1}\n')
        put(os.path.join(self.state, "backups", "settings.json.bak"), b"{}\n")
        put(os.path.join(self.config, "backends.toml"), b"[backends]\n")
        os.makedirs(self.bin)
        self.user_text = BEFORE + AFTER
        self.block = claude_config.doctrine_block(DOCTRINE)
        put(self.doc, BEFORE + self.block + AFTER)
        self.log = os.path.join(self.tmpdir, "igorlm-uninstall.log")

    def env(self, **more) -> dict:
        return ctl_fixture.env(self.home, ctl_fixture.sealed_path(self.tmp), TEMP=self.tmpdir,
                               TMP=self.tmpdir, TMPDIR=self.tmpdir,
                               **({"IGORLM_PATH_KEY": self.key} if WINDOWS else {}), **more)

    def run(self, *words: str, **more) -> subprocess.CompletedProcess:
        return subprocess.run(ctl_fixture.argv(self.root, "uninstall", *words),
                              env=self.env(**more), capture_output=True, text=True,
                              encoding="utf-8", timeout=120, stdin=subprocess.DEVNULL)

    def snapshot(self) -> dict[str, bytes]:
        """Every file under the home with its content."""
        out = {}
        for base, _dirs, files in os.walk(self.home):
            for name in files:
                p = os.path.join(base, name)
                with open(p, "rb") as f:
                    out[os.path.relpath(p, self.home)] = f.read()
        return out

    def dirs(self) -> set[str]:
        return {os.path.relpath(os.path.join(b, d), self.home)
                for b, ds, _ in os.walk(self.home) for d in ds}

    def all_gone(self) -> bool:
        return not any(os.path.exists(p) for p in (self.state, self.config, self.bin))


def ok(r: subprocess.CompletedProcess) -> str:
    out = r.stdout + r.stderr
    assert r.returncode == 0, (r.returncode, out)
    assert "command not found" not in out and "Traceback" not in out, out
    return out


def with_path_key(h: Home, text: str | None, kind=None):
    """Seed the suite's registry key with a Path value (Windows)."""
    import winreg
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, h.key) as handle:
        if text is not None:
            winreg.SetValueEx(handle, "Path", 0, kind or winreg.REG_EXPAND_SZ, text)


def path_value(h: Home):
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, h.key) as handle:
        return winreg.QueryValueEx(handle, "Path")


def drop_key(h: Home) -> None:
    if not WINDOWS:
        return
    import winreg
    top = h.key.split("\\Environment")[0]
    for sub in (h.key, top):
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sub)
        except OSError:
            pass


def keyed(test: Callable[[str], None]) -> Callable[[], None]:
    """Like in_tmp, for a case that touches the registry: the key is deleted in a finally.
    The test must create its Home through `made`, a list it appends to."""
    def wrapper() -> None:
        with tempfile.TemporaryDirectory(prefix="igorlm-uninstall-",
                                         ignore_cleanup_errors=True) as tmp:
            made: list[Home] = []
            try:
                test(os.path.realpath(tmp), made)
            finally:
                for h in made:
                    drop_key(h)
    wrapper.__name__ = test.__name__
    return wrapper


def gone_within(path: str, seconds: float = 60.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not os.path.exists(path):
            return True
        time.sleep(0.25)
    return not os.path.exists(path)


# ---- the cases ------------------------------------------------------------------------------
@in_tmp
def u1_plain_uninstall_leaves_igorlms_own_files_on_purpose(tmp: str) -> None:
    h = Home(tmp)
    before = h.snapshot()
    out = ok(h.run())
    assert "left in place on purpose" in out, out
    assert "igorlmctl uninstall --all" in out, out
    assert "needs a yes" not in out and "what is left is IgorLM's own" not in out, out
    after = h.snapshot()
    assert after == before, sorted(set(before) ^ set(after))
    assert os.path.isdir(h.bin) and h.dirs() >= {os.path.join(".local", "bin")}


@in_tmp
def u2_all_without_a_yes_and_nobody_at_a_terminal_removes_nothing_more(tmp: str) -> None:
    h = Home(tmp)
    before, dirs = h.snapshot(), h.dirs()
    out = ok(h.run("--all"))
    assert "what is left is IgorLM's own:" in out, out
    for path in (h.state, h.config, h.doc, h.bin):
        assert path in out, (path, out)
    assert "--all needs a yes" in out and "Nothing more was removed" in out, out
    assert "left in place on purpose" in out, "the classic list is what it prints then"
    assert h.snapshot() == before and h.dirs() == dirs, "--all without a yes removed something"


@in_tmp
def u3_all_yes_removes_state_config_block_and_the_empty_folder(tmp: str) -> None:
    h = Home(tmp)
    out = ok(h.run("--all", "--yes"))
    assert "needs a yes" not in out, out
    assert not os.path.exists(h.state) and not os.path.exists(h.config), out
    assert not os.path.exists(h.bin), f"the empty ~/.local/bin stayed:\n{out}"
    with open(h.doc, "rb") as f:
        assert f.read() == h.user_text, "the user's own text of CLAUDE.md changed"
    assert claude_config.doctrine_state(h.doc, DOCTRINE) == "none", "a block is left"
    assert "nothing of IgorLM is left on this machine" in out, out
    assert "is your own copy of the code" in out and "it stays" in out, out    # no mark
    assert os.path.isdir(h.root) and os.path.isfile(h.tree), "the tree was touched"


@in_tmp
def u4_a_claude_md_that_held_only_the_block_is_removed(tmp: str) -> None:
    h = Home(tmp)
    put(h.doc, h.block)
    out = ok(h.run("--all", "--yes"))
    assert not os.path.exists(h.doc), out
    assert "it held IgorLM's block and nothing else" in out, out


@keyed
def u5_a_local_bin_that_holds_another_file_stays_with_its_path_entry(tmp: str, made) -> None:
    h = Home(tmp)
    made.append(h)
    other = put(os.path.join(h.bin, "mytool"), b"mine\n")
    entry = h.bin
    if WINDOWS:
        import winreg
        text = rf"C:\Tools\one;{entry};%SystemRoot%\system32"
        with_path_key(h, text)
    out = ok(h.run("--all", "--yes"))
    assert os.path.isfile(other) and os.path.isdir(h.bin), out
    assert "folder igorlmctl was in" not in out, out
    assert not os.path.exists(h.state) and not os.path.exists(h.config), out
    if WINDOWS:
        assert path_value(h) == (text, winreg.REG_EXPAND_SZ), path_value(h)


@keyed
def u6_the_empty_folder_leaves_the_users_own_path(tmp: str, made) -> None:
    h = Home(tmp)
    made.append(h)
    if not WINDOWS:
        assert hostinstall.PATH_SETTABLE is False
        out = ok(h.run("--all", "--yes"))
        assert not os.path.exists(h.bin), out
        assert "its PATH entry" not in out and "your PATH" not in out, out
        return
    import winreg
    entry = h.bin
    with_path_key(h, rf"%SystemRoot%\system32;{entry};C:\Tools\one")
    out = ok(h.run("--all", "--yes"))
    assert not os.path.exists(h.bin), out
    assert "and its entry in your PATH" in out, out
    assert path_value(h) == (r"%SystemRoot%\system32;C:\Tools\one", winreg.REG_EXPAND_SZ), \
        path_value(h)
    # another spelling of the same folder, and a REG_SZ value: kind unchanged
    os.makedirs(h.bin)
    with_path_key(h, r"C:\a;%USERPROFILE%\.LOCAL\bin\;C:\b", winreg.REG_SZ)
    out = ok(h.run("--all", "--yes"))
    assert not os.path.exists(h.bin), out
    assert path_value(h) == (r"C:\a;C:\b", winreg.REG_SZ), path_value(h)


@in_tmp
def u7_a_fetched_tree_is_removed_after_the_command_ends(tmp: str) -> None:
    h = Home(tmp, mark=True)
    out = ok(h.run("--all", "--yes", IGORLM_KEEP_TREE="0"))
    assert "IgorLM itself" in out and "in a moment" in out, out
    assert "is your own copy" not in out, out
    assert os.path.isdir(h.root) or gone_within(h.root), "removed before the command ended?"
    assert gone_within(h.root), f"the tree was not removed within 60 s:\n{out}"
    assert h.all_gone(), out
    with open(h.log, encoding="utf-8") as f:
        assert f"removed {h.root}" in f.read()
    assert not [n for n in os.listdir(h.tmpdir) if n.startswith("igorlm-sweep-")], \
        "the helper's own script was left in the temp folder"


@in_tmp
def u7b_the_keep_tree_switch_keeps_even_a_fetched_tree(tmp: str) -> None:
    h = Home(tmp, mark=True)
    out = ok(h.run("--all", "--yes", IGORLM_KEEP_TREE="1"))
    assert "IgorLM itself" not in out and "in a moment" not in out, out
    assert h.all_gone(), out
    time.sleep(SWEEP_WAIT)
    assert os.path.isfile(h.tree), "IGORLM_KEEP_TREE=1 did not keep the tree"


@in_tmp
def u8_a_tree_without_the_mark_stays_and_is_named_your_own_copy(tmp: str) -> None:
    h = Home(tmp, git=True)                 # a clone, but not one the installer made
    out = ok(h.run("--all", "--yes", IGORLM_KEEP_TREE="0"))
    assert "is your own copy of the code" in out and "it stays" in out, out
    assert h.root in out, out
    assert "IgorLM itself" not in out and "in a moment" not in out, out
    assert h.all_gone(), out
    time.sleep(SWEEP_WAIT)                  # past the helper's delay, had one been started
    assert os.path.isfile(h.tree), out


@in_tmp
def u8b_a_release_app_directory_is_removed_only_where_the_layout_says_it_is_in_force(tmp: str):
    """The default app directory of THIS system (layout.app_root: ~/.local/share/igorlm/app on
    Linux, %LOCALAPPDATA%\\igorlm\\app on Windows) is IgorLM's own and goes after the command
    ends; an app directory somewhere else, when IGORLM_APP_DIR does not name it, stays and is
    named as left."""
    h = Home(tmp)
    default = (os.path.join(h.home, "AppData", "Local", "igorlm", "app") if WINDOWS
               else os.path.join(h.home, ".local", "share", "igorlm", "app"))
    current = ctl_fixture.release_app(default, "0.9.9", "lib")
    r = subprocess.run(ctl_fixture.argv(current, "uninstall", "--all", "--yes"),
                       env=h.env(IGORLM_KEEP_TREE="0"), capture_output=True, text=True,
                       encoding="utf-8", timeout=120, stdin=subprocess.DEVNULL)
    out = ok(r)
    assert "IgorLM itself" in out and "in a moment" in out, out
    assert gone_within(default), f"the default app directory stayed:\n{out}"
    assert h.all_gone(), out
    # not the directory in force: it stays, and is named
    elsewhere = os.path.join(tmp, "elsewhere", "app")
    current = ctl_fixture.release_app(elsewhere, "0.9.9", "lib")
    h2 = Home(os.path.join(tmp, "two"))
    r = subprocess.run(ctl_fixture.argv(current, "uninstall", "--all", "--yes"),
                       env=h2.env(IGORLM_KEEP_TREE="0"), capture_output=True, text=True,
                       encoding="utf-8", timeout=120, stdin=subprocess.DEVNULL)
    out = ok(r)
    assert "IgorLM itself" not in out and "in a moment" not in out, out
    time.sleep(SWEEP_WAIT)
    assert os.path.isdir(elsewhere) and os.path.isfile(os.path.join(current, "RELEASE.json")), out
    assert elsewhere + os.sep in out and "every installed version" in out, \
        f"the app directory that stays is not named:\n{out}"


@in_tmp
def u9_keep_never_asks_and_odd_words_are_refused(tmp: str) -> None:
    h = Home(tmp)
    before, dirs = h.snapshot(), h.dirs()
    out = ok(h.run("--keep"))
    assert "left in place on purpose" in out and "needs a yes" not in out, out
    out = ok(h.run("--keep", "--yes"))
    assert "left in place on purpose" in out, out
    assert h.snapshot() == before and h.dirs() == dirs
    for words, said in ((("--all", "--keep"), "takes --all or --keep, not both (got '--keep')"),
                        (("--keep", "--all", "--yes"), "takes --all or --keep, not both"),
                        (("everything",), "takes --all, --keep and --yes only (got 'everything')"),
                        (("--all", "-y"), "takes --all, --keep and --yes only (got '-y')")):
        r = h.run(*words)
        assert r.returncode == 2, (words, r.returncode, r.stdout, r.stderr)
        assert f"igorlmctl uninstall: {said}" in r.stderr, (words, r.stderr)
        assert "uninstall --help" in r.stderr and r.stdout == "", (words, r.stdout, r.stderr)
        assert h.snapshot() == before and h.dirs() == dirs, f"{words} removed something"


@in_tmp
def u10_a_second_clean_uninstall_finds_nothing_left(tmp: str) -> None:
    h = Home(tmp)
    ok(h.run("--all", "--yes"))
    assert h.all_gone()
    out = ok(h.run("--all", "--yes"))
    assert "what is left is IgorLM's own" not in out, out
    assert "left in place on purpose" in out, out         # nothing to remove: the plain ending
    with open(h.doc, "rb") as f:
        assert f.read() == h.user_text


TESTS = [u1_plain_uninstall_leaves_igorlms_own_files_on_purpose,
         u2_all_without_a_yes_and_nobody_at_a_terminal_removes_nothing_more,
         u3_all_yes_removes_state_config_block_and_the_empty_folder,
         u4_a_claude_md_that_held_only_the_block_is_removed,
         u5_a_local_bin_that_holds_another_file_stays_with_its_path_entry,
         u6_the_empty_folder_leaves_the_users_own_path,
         u7_a_fetched_tree_is_removed_after_the_command_ends,
         u7b_the_keep_tree_switch_keeps_even_a_fetched_tree,
         u8_a_tree_without_the_mark_stays_and_is_named_your_own_copy,
         u8b_a_release_app_directory_is_removed_only_where_the_layout_says_it_is_in_force,
         u9_keep_never_asks_and_odd_words_are_refused,
         u10_a_second_clean_uninstall_finds_nothing_left]

if __name__ == "__main__":
    fx.run(TESTS)
