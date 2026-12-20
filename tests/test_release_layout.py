#!/usr/bin/env python3
"""Tests for igorlm/release/layout.py: the app root, install kind, stable root, the `current`
link switch, crash repair, link removal and pruning (feature_release_updates FR-9, FR-11, FR-12,
NFR-3; Tasks 2.1 and 2.5).

  * T-18  `switch` (one step on both systems: igorlm/hostos/links.py point()): `current`
          always resolves while 1,000 switches run, as seen by a second thread; and a switch
          goes through while a reader holds a file of the running version open;
  * T-19  `repair` over constructed crash states: `current.new` only; `current` + `current.old`;
          `current` missing with both leftovers (the Windows two-rename swap interrupted); a
          leftover pointing at an incomplete version; the state file disagreeing with the link
          (the link wins);
  * EC-8  a crash after the switch and before the state write: the next repair makes the state
          agree with the link;
  * T-21  prune keeps the named versions, removes the others, and never follows a link;
  * T-22  install_kind: git / release / both / neither;
  * T-23  stable_root for <app>/versions/<v> with and without a matching current, for
          <app>/current, and for a checkout; and the bash entry point bash callers use;
  * the two-rename swap (for a link that cannot be switched in one step) leaves no leftovers;
  * remove_link refuses a real directory and never deletes a link's target;
  * RT-08 (bug_release_install_fresh_findings FR-1, EC-5): same_root / inside_root resolve a
          relative `current` link, a trailing separator and a dangling link, and a sibling
          sharing the prefix is never inside; is_beneath is the pure half decide() uses;
          release_app_dir names the app of `current` and of any versions/<v>.

Everything is real directories and links under a temporary directory. The links are the kind
this system has (a symlink on Linux, a directory junction on Windows), made by the layout's own
link function, so no case needs the privilege Windows asks for a symbolic link.

Run: python3 tests/test_release_layout.py
"""
import contextlib
import os
import subprocess
import sys
import tempfile
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fixture as fx  # noqa: E402
from release_client_fixture import fake_complete_version  # noqa: E402
from release_fixture import ROOT  # noqa: E402

sys.path.insert(0, ROOT)
from igorlm.hostos import WINDOWS  # noqa: E402
from igorlm.hostos import install as hostinstall  # noqa: E402
from igorlm.hostos import links as hostlinks  # noqa: E402
from igorlm.release import layout, state  # noqa: E402


def fresh(tmp: str, *versions: str, current: str | None = None) -> layout.Layout:
    """An app root under `tmp` holding complete `versions`, `current` -> `current`."""
    lay = layout.Layout(os.path.join(tmp, "app"))
    for v in versions:
        fake_complete_version(lay.versions, v)
    if current:
        layout.switch(lay, current)
    return lay


def link(lay: layout.Layout, version: str, path: str) -> None:
    """`path` -> versions/<version>, as switch() writes a link (a crash state is built from
    these)."""
    layout._make_link(lay, version, path)


@contextlib.contextmanager
def unremovable(directory: str):
    """While the block runs, `directory` cannot be deleted, by what really stops a delete on
    this system: on Linux its permission bits (its entries cannot be unlinked), on Windows a
    program holding one of its files open (an interpreter still running from an old version).
    Skip where neither holds (root ignores permission bits)."""
    if WINDOWS:
        with open(os.path.join(directory, "in-use"), "w") as held:
            yield
            held.flush()
        return
    if os.geteuid() == 0:
        raise fx.Skip("root ignores directory permissions (a file in use is what stops a "
                      "delete on Windows, and that half of the rule runs there)")
    os.chmod(directory, 0o555)
    try:
        yield
    finally:
        os.chmod(directory, 0o755)


def raises(fn, exc, *words):
    try:
        fn()
    except exc as e:
        for w in words:
            assert w in str(e), (w, str(e))
        return e
    raise AssertionError(f"{fn} did not raise {exc.__name__}")


def t_app_root_honours_the_override_and_has_per_os_defaults():
    assert layout.app_root({"IGORLM_APP_DIR": "/x/app"}, "linux") == "/x/app"
    home = os.path.expanduser("~")
    assert layout.app_root({}, "linux") == os.path.join(home, ".local", "share", "igorlm", "app")
    assert layout.app_root({}, "darwin") == os.path.join(
        home, "Library", "Application Support", "igorlm", "app")
    assert layout.app_root({"LOCALAPPDATA": r"C:\Users\u\AppData\Local"}, "windows") == \
        os.path.join(r"C:\Users\u\AppData\Local", "igorlm", "app")
    raises(lambda: layout.app_root({"IGORLM_APP_DIR": "relative/app"}, "linux"),
           layout.LayoutError, "absolute")
    # "absolute" is judged by the rules of the system asked about, whichever one this is
    for path in (r"C:\x\app", "C:/x/app", r"\\server\share\app"):
        assert layout.app_root({"IGORLM_APP_DIR": path}, "windows") == path
    for path in (r"relative\app", r"\x\app", "/x/app", r"C:app"):
        raises(lambda path=path: layout.app_root({"IGORLM_APP_DIR": path}, "windows"),
               layout.LayoutError, "absolute")
    raises(lambda: layout.app_root({"IGORLM_APP_DIR": r"C:\x\app"}, "linux"),
           layout.LayoutError, "absolute")


def t22_install_kind_git_release_both_neither():
    with tempfile.TemporaryDirectory() as tmp:
        git_tree, rel, both, neither = (os.path.join(tmp, n) for n in ("g", "r", "b", "n"))
        for d in (git_tree, rel, both, neither):
            os.makedirs(d)
        os.makedirs(os.path.join(git_tree, ".git"))
        open(os.path.join(rel, "RELEASE.json"), "w").close()
        os.makedirs(os.path.join(both, ".git"))
        open(os.path.join(both, "RELEASE.json"), "w").close()
        assert layout.install_kind(git_tree) == "git"
        assert layout.install_kind(rel) == "release"
        raises(lambda: layout.install_kind(both), layout.InstallKindError, "both")
        raises(lambda: layout.install_kind(neither), layout.InstallKindError, "neither")
        # a worktree's .git is a file: still a checkout
        wt = os.path.join(tmp, "wt")
        os.makedirs(wt)
        with open(os.path.join(wt, ".git"), "w") as f:
            f.write("gitdir: /elsewhere\n")
        assert layout.install_kind(wt) == "git"


def t23_stable_root_names_current_only_when_current_is_that_version():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.3", "0.9.4", current="0.9.4")
        real_app = os.path.realpath(lay.root)
        cur = os.path.join(real_app, "current")
        assert layout.stable_root(lay.version_dir("0.9.4")) == cur
        assert layout.stable_root(lay.current) == cur
        assert layout.stable_root(lay.version_dir("0.9.3")) == \
            os.path.realpath(lay.version_dir("0.9.3"))
        checkout = os.path.join(tmp, "checkout")
        os.makedirs(checkout)
        assert layout.stable_root(checkout) == os.path.realpath(checkout)


def rt08_same_root_and_inside_root_resolve_links_with_a_separator_boundary():
    # bug_release_install_fresh_findings FR-1, EC-5: the one path-identity helper, on a real tree
    # whose `current` is the link switch() makes (relative where the system has such links).
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.0", current="0.9.0")
        ver = lay.version_dir("0.9.0")
        assert hostlinks.is_link(lay.current) and layout.current_version(lay) == "0.9.0"
        assert layout.same_root(lay.current, ver) and layout.same_root(ver, lay.current)
        assert layout.same_root(lay.current + os.sep, ver)              # a trailing separator
        assert layout.same_root(os.path.join(lay.root, ".", "current"), ver)
        assert not layout.same_root(lay.current, lay.versions)
        inner = os.path.join(lay.current, "igorlm", "server.py")
        assert layout.inside_root(inner, ver) and layout.inside_root(inner, lay.current)
        assert layout.inside_root(os.path.join(ver, "igorlm"), lay.current + os.sep)
        assert not layout.inside_root(lay.current, ver)                  # the root itself
        # siblings sharing the prefix are never inside (EC-5)
        os.makedirs(os.path.join(lay.root, "current2", "igorlm"))
        os.makedirs(os.path.join(lay.versions, "0.9.0-other", "igorlm"))
        assert not layout.inside_root(os.path.join(lay.root, "current2", "igorlm"), lay.current)
        assert not layout.inside_root(os.path.join(lay.versions, "0.9.0-other", "igorlm"), ver)
        # a dangling link compares by where it would lead, and is inside nothing it is not under
        gone = os.path.join(lay.root, "gone")
        os.makedirs(os.path.join(lay.versions, "9.9.9"))
        link(lay, "9.9.9", gone)
        os.rmdir(os.path.join(lay.versions, "9.9.9"))
        assert layout.same_root(gone, os.path.join(lay.versions, "9.9.9"))
        assert not layout.same_root(gone, lay.current)
        assert not layout.inside_root(os.path.join(gone, "igorlm"), lay.current)


def rt08_is_beneath_is_a_pure_string_test_with_a_separator_boundary():
    # decide() compares canonical strings that gather() made; this half never touches the disk.
    sep = os.sep
    root = sep + sep.join(("a", "app", "current"))
    assert layout.is_beneath(root + sep + "x", root)
    assert layout.is_beneath(root + sep + "x", root + sep)
    assert not layout.is_beneath(root, root)
    assert not layout.is_beneath(root + "2" + sep + "x", root)
    assert layout.is_beneath(sep + "x", sep)
    assert layout.canonical(root) == os.path.normcase(os.path.realpath(root))


def rt08b_release_app_dir_names_the_app_of_any_spelling_of_a_release_root():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.0", "0.9.2", current="0.9.2")
        real_app = os.path.realpath(lay.root)
        for root in (lay.current, lay.version_dir("0.9.2"), lay.version_dir("0.9.0")):
            assert layout.release_app_dir(root) == real_app, root
        checkout = os.path.join(tmp, "checkout")
        os.makedirs(checkout)
        assert layout.release_app_dir(checkout) is None


def t23_bash_callers_ask_the_module_for_the_stable_root():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.4", current="0.9.4")
        out = subprocess.run([sys.executable, "-m", "igorlm.release.layout", "stable-root",
                              lay.version_dir("0.9.4")], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout
        assert out == os.path.join(os.path.realpath(lay.root), "current") + "\n", out
        bad = subprocess.run([sys.executable, "-m", "igorlm.release.layout", "kind", tmp],
                             cwd=ROOT, capture_output=True, text=True)
        assert bad.returncode == 2 and "neither" in bad.stderr, (bad.returncode, bad.stderr)


def t_switch_points_current_at_a_version_with_a_relative_link():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.3", "0.9.4", current="0.9.3")
        assert layout.current_version(lay) == "0.9.3"
        layout.switch(lay, "0.9.4")
        assert layout.current_version(lay) == "0.9.4"
        assert hostlinks.is_link(lay.current) and not os.path.lexists(lay.current_new)
        with open(os.path.join(lay.current, "RELEASE.json"), "rb") as f:
            assert b'"0.9.4"' in f.read()
        # The link is relative where this system has relative links, so the app folder can be
        # moved there; a junction holds an absolute path and does not follow the move.
        if not WINDOWS:
            assert os.readlink(lay.current) == os.path.join("versions", "0.9.4")
        moved = layout.Layout(os.path.join(tmp, "moved"))
        os.rename(lay.root, moved.root)
        assert (layout.current_version(moved) == "0.9.4") is hostlinks.MOVABLE
        layout.switch(moved, "0.9.3")                             # and a switch mends it
        assert layout.current_version(moved) == "0.9.3"


def t_switch_refuses_an_incomplete_or_missing_version():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.3", current="0.9.3")
        os.makedirs(lay.version_dir("0.9.5"))                     # no RELEASE.json, no venv
        raises(lambda: layout.switch(lay, "0.9.5"), layout.LayoutError, "not complete")
        raises(lambda: layout.switch(lay, "0.9.9"), layout.LayoutError, "not complete")
        raises(lambda: layout.switch(lay, "../x"), layout.LayoutError, "version")
        assert layout.current_version(lay) == "0.9.3"


def t_the_two_rename_swap_works_on_posix_and_leaves_no_leftovers():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.3", "0.9.4", current="0.9.3")
        layout.switch(lay, "0.9.4", atomic_replace=False)
        assert layout.current_version(lay) == "0.9.4"
        assert not os.path.lexists(lay.current_old) and not os.path.lexists(lay.current_new)
        assert os.path.isfile(os.path.join(lay.version_dir("0.9.3"), "RELEASE.json"))


def t18_current_always_resolves_during_1000_switches():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.3", "0.9.4", current="0.9.3")
        stop, misses, looks = threading.Event(), [], [0]

        def watch():
            probe = os.path.join(lay.current, "RELEASE.json")
            while not stop.is_set():
                looks[0] += 1
                if not os.path.isfile(probe):
                    misses.append(looks[0])

        t = threading.Thread(target=watch)
        t.start()
        try:
            for i in range(1000):
                layout.switch(lay, "0.9.4" if i % 2 == 0 else "0.9.3")
        finally:
            stop.set()
            t.join()
        assert not misses, f"current did not resolve {len(misses)} times of {looks[0]}"
        assert looks[0] > 0


def t18_a_switch_goes_through_while_the_running_version_is_in_use():
    # What an update meets: the old version's interpreter is running (here: this process holds
    # its file open and a child's working directory is `current`), and the switch must neither
    # fail nor touch that file. On Windows an open file cannot be renamed or replaced, so this
    # only holds because the switch changes the link and nothing under versions/.
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.3", "0.9.4", current="0.9.3")
        child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                                 cwd=lay.current, stdin=subprocess.PIPE)
        try:
            with open(layout.tree.venv_python(lay.current), "rb") as running, \
                    open(os.path.join(lay.current, "RELEASE.json"), "rb") as old:
                layout.switch(lay, "0.9.4")
                assert layout.current_version(lay) == "0.9.4"
                assert b'"0.9.3"' in old.read(), "the open file of the old version changed"
                assert running.read() == b""
            with open(os.path.join(lay.current, "RELEASE.json"), "rb") as new:
                assert b'"0.9.4"' in new.read()
            assert not os.path.lexists(lay.current_new)
        finally:
            child.communicate(b"")


def t19_repair_finishes_a_switch_left_as_current_new_only():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.3", "0.9.4", current="0.9.3")
        state.save(lay.state_file, state.ReleaseState(current="0.9.3"))
        link(lay, "0.9.4", lay.current_new)
        layout.remove_link(lay.current)
        actions = layout.repair(lay)
        assert layout.current_version(lay) == "0.9.4", actions
        assert not os.path.lexists(lay.current_new)
        st = state.load(lay.state_file)
        assert (st.current, st.previous) == ("0.9.4", "0.9.3"), st


def t19_repair_drops_a_current_old_leftover_and_keeps_its_target():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.3", "0.9.4", current="0.9.4")
        link(lay, "0.9.3", lay.current_old)
        layout.repair(lay)
        assert layout.current_version(lay) == "0.9.4"
        assert not os.path.lexists(lay.current_old)
        assert os.path.isfile(os.path.join(lay.version_dir("0.9.3"), "RELEASE.json"))


def t19_repair_after_the_first_of_two_renames_completes_the_switch():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.3", "0.9.4", current="0.9.3")
        link(lay, "0.9.4", lay.current_new)
        os.rename(lay.current, lay.current_old)                   # crash here
        layout.repair(lay)
        assert layout.current_version(lay) == "0.9.4"
        assert not os.path.lexists(lay.current_new) and not os.path.lexists(lay.current_old)


def t19_repair_restores_current_old_when_the_new_target_is_incomplete():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.3", current="0.9.3")
        os.makedirs(lay.version_dir("0.9.4"))                     # incomplete
        link(lay, "0.9.4", lay.current_new)
        os.rename(lay.current, lay.current_old)
        layout.repair(lay)
        assert layout.current_version(lay) == "0.9.3"
        assert not os.path.lexists(lay.current_new) and not os.path.lexists(lay.current_old)


def t19_ec8_the_state_file_follows_the_link():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.2", "0.9.3", "0.9.4", current="0.9.3")
        state.save(lay.state_file, state.ReleaseState(current="0.9.3", previous="0.9.2"))
        layout.switch(lay, "0.9.4")                               # crash before the state write
        actions = layout.repair(lay)
        st = state.load(lay.state_file)
        assert (st.current, st.previous) == ("0.9.4", "0.9.3"), (st, actions)
        assert any("state" in a for a in actions), actions
        assert layout.repair(lay) == [], "a second repair found more to do"


def t19_an_unreadable_state_file_is_set_aside_and_rebuilt_from_the_link():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.3", "0.9.4", current="0.9.4")
        with open(lay.state_file, "w") as f:
            f.write('{"current": "0.9.')                          # truncated
        actions = layout.repair(lay)
        st = state.load(lay.state_file)
        assert (st.current, st.previous) == ("0.9.4", None), st
        aside = [n for n in os.listdir(lay.root) if n.startswith("release-state.json.unreadable")]
        assert len(aside) == 1, os.listdir(lay.root)
        assert any("unreadable" in a for a in actions), actions


def t_remove_link_never_recurses():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.3", current="0.9.3")
        layout.remove_link(lay.current)
        assert not os.path.lexists(lay.current)
        assert os.path.isfile(os.path.join(lay.version_dir("0.9.3"), "RELEASE.json"))
        raises(lambda: layout.remove_link(lay.version_dir("0.9.3")), layout.LayoutError,
               "not a link")
        assert os.path.isdir(lay.version_dir("0.9.3"))
        layout.remove_link(os.path.join(tmp, "absent"))           # nothing there: no error


def t21_prune_keeps_current_and_previous_and_never_follows_links():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.1", "0.9.2", "0.9.3", "0.9.4", current="0.9.4")
        outside = os.path.join(tmp, "outside")
        os.makedirs(outside)
        open(os.path.join(outside, "keep-me"), "w").close()
        hostlinks.directory(outside, os.path.join(lay.version_dir("0.9.1"), "link-out"))
        hostlinks.directory(outside, os.path.join(lay.versions, "0.9.0"))  # where a version goes
        os.makedirs(os.path.join(lay.staging, "dl"))
        open(os.path.join(lay.versions, "stray.txt"), "w").close()
        result = layout.prune(lay, keep={"0.9.4", "0.9.3"})
        assert sorted(os.listdir(lay.versions)) == ["0.9.3", "0.9.4"], os.listdir(lay.versions)
        assert sorted(result.removed) == ["0.9.0", "0.9.1", "0.9.2", "stray.txt"], result
        assert os.path.isfile(os.path.join(outside, "keep-me")), "prune followed a link"
        assert not os.path.exists(lay.staging)
        assert result.busy == []


def t21_prune_never_removes_the_current_target_even_if_not_named():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.3", "0.9.4", current="0.9.4")
        layout.prune(lay, keep={"0.9.3"})
        assert sorted(os.listdir(lay.versions)) == ["0.9.3", "0.9.4"]


def t_ec10_a_version_that_cannot_be_removed_is_reported_busy_not_raised():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.2", "0.9.3", "0.9.4", current="0.9.4")
        with unremovable(os.path.join(lay.version_dir("0.9.2"), ".venv")):
            result = layout.prune(lay, keep={"0.9.4", "0.9.3"})
            assert result.busy == ["0.9.2"], result
            assert os.path.isdir(lay.version_dir("0.9.2"))
            assert layout.current_version(lay) == "0.9.4"
        assert layout.prune(lay, keep={"0.9.4", "0.9.3"}).removed == ["0.9.2"]


def t_installed_versions_are_ordered_by_version_not_text():
    with tempfile.TemporaryDirectory() as tmp:
        lay = fresh(tmp, "0.9.10", "0.9.9", "0.10.0")
        os.makedirs(os.path.join(lay.versions, "not-a-version"))
        assert layout.installed_versions(lay) == ["0.9.9", "0.9.10", "0.10.0"]


def t_layout_is_stdlib_only_and_runs_on_the_system_python():
    code = (f"import sys; sys.path.insert(0, {ROOT!r}); import igorlm.release.layout;"
            " print(sorted(m for m in sys.modules if m.startswith('cryptography')))")
    out = subprocess.run([hostinstall.system_python(), "-I", "-c", code], capture_output=True,
                         text=True, check=True).stdout
    assert out.strip() == "[]", out


if __name__ == "__main__":
    fx.run([t_app_root_honours_the_override_and_has_per_os_defaults,
            t22_install_kind_git_release_both_neither,
            t23_stable_root_names_current_only_when_current_is_that_version,
            t23_bash_callers_ask_the_module_for_the_stable_root,
            rt08_same_root_and_inside_root_resolve_links_with_a_separator_boundary,
            rt08_is_beneath_is_a_pure_string_test_with_a_separator_boundary,
            rt08b_release_app_dir_names_the_app_of_any_spelling_of_a_release_root,
            t_switch_points_current_at_a_version_with_a_relative_link,
            t_switch_refuses_an_incomplete_or_missing_version,
            t_the_two_rename_swap_works_on_posix_and_leaves_no_leftovers,
            t18_current_always_resolves_during_1000_switches,
            t18_a_switch_goes_through_while_the_running_version_is_in_use,
            t19_repair_finishes_a_switch_left_as_current_new_only,
            t19_repair_drops_a_current_old_leftover_and_keeps_its_target,
            t19_repair_after_the_first_of_two_renames_completes_the_switch,
            t19_repair_restores_current_old_when_the_new_target_is_incomplete,
            t19_ec8_the_state_file_follows_the_link,
            t19_an_unreadable_state_file_is_set_aside_and_rebuilt_from_the_link,
            t_remove_link_never_recurses,
            t21_prune_keeps_current_and_previous_and_never_follows_links,
            t21_prune_never_removes_the_current_target_even_if_not_named,
            t_ec10_a_version_that_cannot_be_removed_is_reported_busy_not_raised,
            t_installed_versions_are_ordered_by_version_not_text,
            t_layout_is_stdlib_only_and_runs_on_the_system_python])
