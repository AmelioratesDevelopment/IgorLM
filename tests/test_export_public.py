#!/usr/bin/env python3
"""The public export (feature_open_source_release FR-8..FR-11, NFR-3).

Phase 2: the allowlist matcher of tools/release/public.txt (T-24, and T-25's "every path is a
decision" rule at the matcher level). Phase 3: tools/release/export_public.py itself (T-25..T-36
and the refusals around them), run as the maintainer runs it: a subprocess, against real git
repositories in a temporary directory. Nothing here is a test double. Every subprocess gets a
throwaway HOME and XDG tree, an empty XDG_RUNTIME_DIR, a dead session bus and no git user or
system config; no test touches a remote (the one remote a test adds is never contacted).
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from igorlm.hostos import files as hostfiles  # noqa: E402
from tests.release_fixture import git, git_repo, git_symlink, write_files  # noqa: E402
from tools.release import archive  # noqa: E402
from tools.release import export_public as ep  # noqa: E402

LIST = """\
# a comment
tests/
README.md
requirements*.txt
-tests/release_spike_*
-tests/fixtures/private/
-.claude/
.claude-plugin/
"""


def classify(paths):
    return archive.select_public(paths, archive.parse_public_list(LIST))


def t24_the_most_specific_entry_wins():
    """T-24: include tests/, exclude tests/release_spike_* -> the spike files are excluded, every
    other test is included; a nested directory exclude wins over its parent's include."""
    sel = classify(["tests/test_a.py", "tests/release_spike_y.sh", "tests/release_spike_x.ps1",
                    "tests/fixtures/private/a.json", "tests/fixtures/public/b.json", "README.md",
                    "requirements.txt", "requirements-bench.txt", ".claude/CLAUDE.md",
                    ".claude-plugin/marketplace.json"])
    assert sel.files == [".claude-plugin/marketplace.json", "README.md", "requirements-bench.txt",
                         "requirements.txt", "tests/fixtures/public/b.json", "tests/test_a.py"], sel
    assert sel.excluded == [".claude/CLAUDE.md", "tests/fixtures/private/a.json",
                            "tests/release_spike_x.ps1", "tests/release_spike_y.sh"], sel
    assert sel.unclassified == [], sel


def t24_a_glob_stays_inside_one_path_segment():
    """`*` never crosses "/": tests/release_spike_* does not reach into a subdirectory."""
    sel = classify(["tests/release_spike_dir/inner.py"])
    assert sel.files == ["tests/release_spike_dir/inner.py"], sel


def t24_compiled_python_is_never_selected():
    sel = classify(["tests/__pycache__/x.cpython-312.pyc", "tests/y.pyc"])
    assert sel.files == [] and sel.unclassified == [], sel


def t25_an_unclassified_path_is_reported():
    """T-25, EC-15 (matcher level): a path on neither list is named, never silently dropped."""
    sel = classify(["NOTES.md", "newdir/file.py", "README.md"])
    assert sel.unclassified == ["NOTES.md", "newdir/file.py"], sel
    assert sel.files == ["README.md"], sel


def t24_bad_lists_are_refused():
    """An entry that is absolute, climbs with .., uses a glob other than *, or is listed twice
    (same or opposite side) is an ArchiveError naming the line."""
    for text in ("/abs\n", "a/../b\n", "a/b?\n", "a/[bc]\n", "x/**/y\n", "tests/\n-tests/\n",
                 "README.md\nREADME.md\n", "-\n", "- tests/release_spike_x.sh\n", "tests /x\n"):
        try:
            archive.parse_public_list(text)
        except archive.ArchiveError as e:
            assert "public.txt line" in str(e), str(e)
        else:
            raise AssertionError(f"accepted {text!r}")


def t24_an_exclude_that_matches_nothing_is_reported():
    """A mistyped exclude (here a wrong case) matches no path: it is listed, so the repo-layout
    test can refuse it in the private checkout."""
    entries = archive.parse_public_list("tests/\n-tests/Release_spike_*\n-.claude/\n")
    sel = archive.select_public(["tests/release_spike_x.sh", ".claude/a.md"], entries)
    assert sel.files == ["tests/release_spike_x.sh"], sel
    assert sel.unused_excludes == ["tests/Release_spike_*"], sel


# ---- Phase 3: export_public.py ---------------------------------------------------------------
EXPORT = os.path.join(ROOT, "tools", "release", "export_public.py")
PUBLIC_LIST = """\
igorlm/
bin/
docs/
assets/
tools/
install.sh
README.md
-.claude/
-docs/private.md
-tools/release/public-denylist.txt
-tools/release/release.pilot.json
"""
SECRET = "intra" + "net-box-" + "77"          # the scratch denylist's one private value
DENYLIST = f"# a scratch denylist\nliteral: {SECRET}\n"
SECRET_RULE = "denylist:2"
IDENTITY = {"author_name": "Pat Public", "author_email": "4242+pat@users.noreply.github.com",
            "repo_url": "https://github.com/example-org/Project", "default_branch": "main"}
README = ("# Project\n\nSee [the guide](docs/guide.md), [top](#project), "
          "[a site](https://example.com/x) and ![logo](assets/logo.png \"Logo\").\n")
PNG = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + bytes(20)
EXPORTED = sorted(["README.md", "assets/logo.png", "bin/tool", "docs/guide.md", "install.sh",
                   "igorlm/__init__.py", "igorlm/app.py", "tools/release/public.json",
                   "tools/release/public.txt"])


def private_files(**overrides):
    """The scratch private tree; an override maps a path to new content, or None to drop it."""
    files = {"igorlm/__init__.py": "", "igorlm/app.py": "print('hi')\n",
             "bin/tool": "#!/bin/sh\necho tool\n", "install.sh": "#!/bin/sh\necho install\n",
             "README.md": README,
             "docs/guide.md": "# Guide\n\nBack to [the readme](../README.md#project).\n",
             "docs/private.md": "internal notes\n", "assets/logo.png": PNG,
             "tools/release/public.txt": PUBLIC_LIST,
             "tools/release/public.json": json.dumps(IDENTITY, indent=2) + "\n",
             "tools/release/public-denylist.txt": DENYLIST,
             "tools/release/release.pilot.json": "{}\n", ".claude/CLAUDE.md": "agents\n"}
    for path, content in overrides.items():
        if content is None:
            files.pop(path)
        else:
            files[path] = content
    return files


def private_repo(tmp, tag="v0.1.0", files=None):
    """A real private repository with one commit of `files` (default private_files()), tagged."""
    repo = os.path.join(tmp, "private")
    git_repo(repo, private_files() if files is None else files,
             executable=("install.sh", "bin/tool"), tag=tag)
    return repo


def next_release(repo, tag, changes, force=False):
    """Commit `changes` (path -> content, or None to delete) in `repo` and tag it."""
    for path, content in changes.items():
        if content is None:
            git(repo, "rm", "-q", path)
        else:
            write_files(repo, {path: content})
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "private history: " + tag)
    git(repo, "tag", *(["-f"] if force else []), tag)


def public_repo(tmp, name="public", *init_args):
    """An empty public repository (`git init -b main` unless `init_args` say otherwise)."""
    path = os.path.join(tmp, name)
    os.makedirs(path)
    git(path, "init", "-q", *(init_args or ("-b", "main")))
    return path


def isolated_env(tmp):
    """A throwaway HOME/XDG tree, an empty runtime dir, a dead bus, no git user/system config."""
    home, runtime = os.path.join(tmp, "home"), os.path.join(tmp, "runtime")
    os.makedirs(runtime, exist_ok=True)
    os.makedirs(home, exist_ok=True)
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8", "HOME": home,
            "XDG_CONFIG_HOME": os.path.join(home, ".config"),
            "XDG_STATE_HOME": os.path.join(home, ".local", "state"),
            "XDG_DATA_HOME": os.path.join(home, ".local", "share"),
            "XDG_CACHE_HOME": os.path.join(home, ".cache"), "XDG_RUNTIME_DIR": runtime,
            "DBUS_SESSION_BUS_ADDRESS": "unix:path=" + os.path.join(runtime, "no-bus"),
            "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def export(tmp, private, tag, public, *extra):
    """Run export_public.py as the maintainer would; the CompletedProcess (text)."""
    return subprocess.run([sys.executable, EXPORT, "--private", private, "--tag", tag,
                           "--public", public, *extra], env=isolated_env(tmp),
                          capture_output=True, text=True, timeout=120)


def out(r):
    return r.stdout + r.stderr


def ok(r):
    assert r.returncode == 0, f"exit {r.returncode}:\n{out(r)}"


def refused(r, *needles, named_path=""):
    """Exit 1 and every needle in the output; the private value is never echoed (except as
    part of `named_path`, a file whose very name holds it: the maintainer must find it)."""
    assert r.returncode == 1, f"exit {r.returncode}:\n{out(r)}"
    for needle in needles:
        assert needle in out(r), f"{needle!r} not in:\n{out(r)}"
    text = out(r).replace(named_path, "") if named_path else out(r)
    assert SECRET not in text, f"the private value was echoed:\n{out(r)}"


def state(public):
    """Everything an export could change in `public`: refs, object counts, the work tree."""
    return (git(public, "for-each-ref", "--format=%(refname) %(objectname)"),
            git(public, "count-objects", "-v"), git(public, "status", "--porcelain"),
            sorted(os.listdir(public)))


def tree_files(public, rev="main"):
    return git(public, "ls-tree", "-r", "--name-only", rev).splitlines()


def mode_of(public, path, rev="main"):
    return git(public, "ls-tree", rev, "--", path).split()[0]


def t26_first_export_is_one_root_commit_with_the_public_identity():
    """T-26 (FR-9): one root commit whose tree is the allowlisted files, the identity of
    public.json as author and committer, the default message `<repo name> <version>`, an
    annotated tag by the same identity, a checked-out work tree, and the push command printed."""
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        r = export(tmp, private, "v0.1.0", public)
        ok(r)
        assert git(public, "rev-list", "--count", "main") == "1"
        assert git(public, "log", "-1", "--format=%P", "main") == ""
        assert tree_files(public) == EXPORTED, tree_files(public)
        stamp = git(private, "show", "-s", "--format=%ct", "v0.1.0^{commit}")
        assert git(public, "show", "-s", "--format=%at %ct %ai", "main").startswith(
            f"{stamp} {stamp} "), "the dates are not the tagged commit's"
        assert git(public, "show", "-s", "--format=%ci", "main").endswith("+0000")
        who = "Pat Public <4242+pat@users.noreply.github.com>"
        assert git(public, "log", "-1", "--format=%an <%ae>|%cn <%ce>|%B", "main") \
            == f"{who}|{who}|Project 0.1.0", git(public, "log", "-1", "--format=%an|%cn|%B")
        assert git(public, "cat-file", "-t", "v0.1.0") == "tag"
        assert git(public, "rev-parse", "v0.1.0^{commit}") == git(public, "rev-parse", "main")
        tagger = git(public, "for-each-ref", "refs/tags/v0.1.0",
                     "--format=%(taggername) %(taggeremail)|%(contents)")
        assert tagger == f"{who}|Project 0.1.0", tagger
        assert git(public, "status", "--porcelain") == ""
        with open(os.path.join(public, "docs", "guide.md"), encoding="utf-8") as f:
            assert f.read().startswith("# Guide")
        assert f"git -C {public} push origin main v0.1.0" in r.stdout, r.stdout
        assert git(public, "remote") == "", "the export added a remote"


def t26_private_history_never_reaches_the_public_repo():
    """D-O3, OD-11, OD-12: neither the private commit, nor its message, nor its identity."""
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        ok(export(tmp, private, "v0.1.0", public))
        private_head = git(private, "rev-parse", "v0.1.0^{commit}")
        r = subprocess.run(["git", "-C", public, "cat-file", "-e", private_head],
                           env=isolated_env(tmp), capture_output=True)
        assert r.returncode != 0, "the private commit is in the public repo"
        log = git(public, "log", "--all", "--format=%an %ae %cn %ce %B")
        assert "release fixture" not in log and "t@e" not in log, log


def t27_a_second_export_is_one_commit_on_the_first():
    """T-27 (FR-9): the v0.2.0 export's parent is the v0.1.0 export; a deleted file is gone."""
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        ok(export(tmp, private, "v0.1.0", public))
        next_release(private, "v0.2.0", {"igorlm/app.py": None, "igorlm/new.py": "x = 1\n"})
        ok(export(tmp, private, "v0.2.0", public))
        assert git(public, "rev-list", "--count", "main") == "2"
        assert git(public, "rev-parse", "main^") == git(public, "rev-parse", "v0.1.0^{commit}")
        names = tree_files(public)
        assert "igorlm/new.py" in names and "igorlm/app.py" not in names, names
        assert not os.path.exists(os.path.join(public, "igorlm", "app.py"))
        assert os.path.isfile(os.path.join(public, "igorlm", "new.py"))
        assert git(public, "log", "-1", "--format=%B", "main") == "Project 0.2.0"


def t28_executable_bits_are_kept():
    """T-28, EC-21: install.sh and bin/* stay 100755 in the exported tree (git's own record of
    the mode: what everyone who clones the public repository receives, whichever system the
    maintainer exported on), and in the work tree where files have an execute bit."""
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        ok(export(tmp, private, "v0.1.0", public))
        for path in ("install.sh", "bin/tool"):
            assert mode_of(private, path, "v0.1.0") == "100755", "the fixture's own tree"
            assert mode_of(public, path) == "100755", (path, mode_of(public, path))
            if hostfiles.MODES_ENFORCED:       # Windows files have no execute bit to keep
                assert os.access(os.path.join(public, path), os.X_OK), path
        assert mode_of(public, "README.md") == "100644"
        assert git(public, "status", "--porcelain") == "", "the checked-out tree is not clean"


def t29_the_same_tag_gives_the_same_tree():
    """T-29 (NFR-3): two fresh public repos get the same tree id (and the same commit id: the
    dates come from the private tag's commit, not the clock)."""
    with tempfile.TemporaryDirectory() as tmp:
        private = private_repo(tmp)
        one, two = public_repo(tmp, "one"), public_repo(tmp, "two")
        ok(export(tmp, private, "v0.1.0", one))
        ok(export(tmp, private, "v0.1.0", two))
        for rev in ("main^{tree}", "main", "v0.1.0"):
            assert git(one, "rev-parse", rev) == git(two, "rev-parse", rev), rev


def t30_a_missing_or_empty_denylist_is_refused():
    """T-30, EC-16: no denylist at the tag, or one without entries -> refused, nothing written."""
    for content in (None, "# only a comment\n\n"):
        with tempfile.TemporaryDirectory() as tmp:
            files = private_files(**{"tools/release/public-denylist.txt": content})
            private, public = private_repo(tmp, files=files), public_repo(tmp)
            before = state(public)
            refused(export(tmp, private, "v0.1.0", public), "tools/release/public-denylist.txt")
            assert state(public) == before


def t31_a_denylisted_value_is_refused_where_it_is():
    """T-31, EC-13, EC-14: a value in a text file (path:line: rule), in a binary file and in a
    path name; all reported in one run, the value never echoed, nothing written."""
    with tempfile.TemporaryDirectory() as tmp:
        files = private_files(**{"docs/guide.md": f"# Guide\n\nhost {SECRET} here\n",
                                 "assets/logo.png": PNG + b"tEXt" + SECRET.upper().encode(),
                                 f"docs/{SECRET}.txt": "x\n"})
        private, public = private_repo(tmp, files=files), public_repo(tmp)
        before = state(public)
        refused(export(tmp, private, "v0.1.0", public), f"docs/guide.md:3: {SECRET_RULE}",
                f"assets/logo.png: binary: {SECRET_RULE}", f"path: {SECRET_RULE}",
                named_path=f"docs/{SECRET}.txt")
        assert state(public) == before


def t32_the_message_and_the_identity_are_scrubbed():
    """T-32 (FR-10, OD-11, OD-12): a --message-file or a public.json identity holding a private
    value is refused; a clean message file becomes the commit and the tag message."""
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        bad = os.path.join(tmp, "bad.txt")
        with open(bad, "w", encoding="utf-8") as f:
            f.write(f"Release notes\n\nfixed {SECRET}\n")
        before = state(public)
        refused(export(tmp, private, "v0.1.0", public, "--message-file", bad),
                f"message:3: {SECRET_RULE}")
        assert state(public) == before
        good = os.path.join(tmp, "good.txt")
        with open(good, "w", encoding="utf-8") as f:
            f.write("Project 0.1.0\n\nThe first public release.\n")
        ok(export(tmp, private, "v0.1.0", public, "--message-file", good))
        expect = "Project 0.1.0\n\nThe first public release."
        assert git(public, "log", "-1", "--format=%B", "main") == expect
        assert git(public, "for-each-ref", "refs/tags/v0.1.0", "--format=%(contents)") == expect
    with tempfile.TemporaryDirectory() as tmp:
        who = dict(IDENTITY, author_name=f"Pat {SECRET}")
        files = private_files(**{"tools/release/public.json": json.dumps(who)})
        private, public = private_repo(tmp, files=files), public_repo(tmp)
        refused(export(tmp, private, "v0.1.0", public), f"public.json identity:1: {SECRET_RULE}")


def t32_a_placeholder_identity_is_refused():
    """OD-11: a public.json whose email still holds the placeholder mark is refused; no export
    may use it."""
    with tempfile.TemporaryDirectory() as tmp:
        who = dict(IDENTITY, author_email=f"{ep.PLACEHOLDER_MARK}@users.noreply.github.com")
        files = private_files(**{"tools/release/public.json": json.dumps(who)})
        private, public = private_repo(tmp, files=files), public_repo(tmp)
        before = state(public)
        refused(export(tmp, private, "v0.1.0", public), "placeholder", ep.PUBLIC_JSON_PATH)
        refused(export(tmp, private, "v0.1.0", public, "--dry-run"), "placeholder")
        assert state(public) == before


def t32_a_bad_public_json_is_refused():
    """A public.json that is missing, not JSON, lacks a field or names a non-GitHub URL."""
    bad = (None, "{not json", json.dumps({"author_name": "Pat"}),
           json.dumps(dict(IDENTITY, repo_url="http://github.com/o/r")),
           json.dumps(dict(IDENTITY, author_email="no-at-sign")),
           json.dumps(dict(IDENTITY, default_branch="ma in")))
    for content in bad:
        with tempfile.TemporaryDirectory() as tmp:
            files = private_files(**{"tools/release/public.json": content})
            private, public = private_repo(tmp, files=files), public_repo(tmp)
            refused(export(tmp, private, "v0.1.0", public), ep.PUBLIC_JSON_PATH)


def t33_a_diverged_public_main_is_refused():
    """T-33, EC-17: a commit on the public main after the last export (e.g. a merge on GitHub)
    -> refused with the reason and the way out, nothing written."""
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        ok(export(tmp, private, "v0.1.0", public))
        write_files(public, {"EXTRA.md": "a merged PR\n"})
        git(public, "add", "-A")
        git(public, "commit", "-qm", "merged on GitHub")
        next_release(private, "v0.2.0", {"igorlm/new.py": "x = 1\n"})
        before = state(public)
        refused(export(tmp, private, "v0.2.0", public), "v0.1.0", "OD-15")
        assert state(public) == before


def t34_a_re_export_is_idempotent_or_refused():
    """T-34, EC-18: the same tag with the same tree -> "already exported", exit 0, nothing
    written; the tag moved to different content in the private repo -> refused."""
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        ok(export(tmp, private, "v0.1.0", public))
        before = state(public)
        r = export(tmp, private, "v0.1.0", public)
        ok(r)
        assert "already exported" in r.stdout, r.stdout
        assert state(public) == before
        next_release(private, "v0.1.0", {"docs/guide.md": "# Guide\n\nchanged\n"}, force=True)
        refused(export(tmp, private, "v0.1.0", public), "v0.1.0", "differs")
        assert state(public) == before


def t34_an_older_version_than_the_last_export_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        next_release(private, "v0.2.0", {"igorlm/new.py": "x = 1\n"})
        ok(export(tmp, private, "v0.2.0", public))
        before = state(public)
        refused(export(tmp, private, "v0.1.0", public), "v0.2.0")
        assert state(public) == before


def t35_a_symlink_is_refused():
    """T-35, EC-19: a symlink the export would take -> refused naming it."""
    with tempfile.TemporaryDirectory() as tmp:
        private = private_repo(tmp)
        git_symlink(private, "docs/link.md", "guide.md")
        next_release(private, "v0.1.0", {}, force=True)
        public = public_repo(tmp)
        before = state(public)
        refused(export(tmp, private, "v0.1.0", public), "docs/link.md", "symlink")
        assert state(public) == before


def t35_a_private_file_in_the_selection_is_refused():
    """T-35, EC-24: public.txt edited so the denylist, the pilot config or .claude/ would be
    exported -> refused by the self-check (independent of the allowlist)."""
    cases = (("-tools/release/public-denylist.txt\n", "", "tools/release/public-denylist.txt"),
             ("-tools/release/release.pilot.json\n", "", "tools/release/release.pilot.json"),
             ("-.claude/\n", ".claude/\n", ".claude/CLAUDE.md"))
    for old, new, path in cases:
        with tempfile.TemporaryDirectory() as tmp:
            files = private_files(**{"tools/release/public.txt": PUBLIC_LIST.replace(old, new)})
            private, public = private_repo(tmp, files=files), public_repo(tmp)
            before = state(public)
            refused(export(tmp, private, "v0.1.0", public), path, "never exported")
            assert state(public) == before


def t25_an_unclassified_path_refuses_the_export():
    """T-25, EC-15 (export level): a tracked path on neither list -> refused naming it."""
    with tempfile.TemporaryDirectory() as tmp:
        files = private_files(**{"newdir/file.py": "x = 1\n", "NOTES.md": "later\n"})
        private, public = private_repo(tmp, files=files), public_repo(tmp)
        before = state(public)
        refused(export(tmp, private, "v0.1.0", public), "unclassified", "newdir/file.py", "NOTES.md")
        assert state(public) == before


def t36_a_dangling_markdown_link_is_refused():
    """T-36, EC-20 (FR-11): a link to an excluded file and a link to no file -> refused naming
    the file and the link; #anchor, https:// and links into the export pass (the fixture)."""
    with tempfile.TemporaryDirectory() as tmp:
        readme = README + "\nSee [notes](docs/private.md) and [gone](docs/missing.md#x).\n"
        private = private_repo(tmp, files=private_files(**{"README.md": readme}))
        public = public_repo(tmp)
        before = state(public)
        refused(export(tmp, private, "v0.1.0", public), "README.md", "docs/private.md",
                "docs/missing.md")
        assert state(public) == before


def md(text):
    return ep.dangling_links({"a/doc.md": text.encode()}, {"a/doc.md", "a/b.md", "c/d.txt"})


def t36_the_link_check_reads_markdown_links_only():
    """FR-11 unit: inline links, images, reference definitions and HTML href/src are checked
    (relative to the file, or to the repo root with a leading "/"); anchors, schemes, mailto,
    code spans and fenced code are not."""
    assert md("[x](b.md) [y](./b.md#h) ![z](../c/d.txt 'T') [r][1]\n\n[1]: <b.md>\n"
              "<img src=\"/c/d.txt\"> [w](/a/) [q](b.md?plain=1)") == []
    assert md("[x](#top) [y](https://example.com/z) [m](mailto:a@example.com)\n"
              "`[no](gone.md)`\n```\n[no](gone.md)\n```\n~~~\n![no](gone.png)\n~~~\n") == []
    found = md("[x](gone.md)\n\n[r]: ../c/none.txt\n<a href=\"missing/\">m</a>\n[s](b%20c.md)")
    assert found == ["a/doc.md:1: gone.md", "a/doc.md:3: ../c/none.txt",
                     "a/doc.md:4: missing/", "a/doc.md:5: b%20c.md"], found


def t36_a_link_that_climbs_out_of_the_repo_is_dangling():
    assert md("[x](../../outside.md)") == ["a/doc.md:1: ../../outside.md"]


def t36_wrapped_nested_and_html_links_are_checked():
    """FR-11 (gate M1): link text or a target on the next line, two levels of [] in the text, a
    badge image inside a link, HTML split over lines, unquoted or on <video>; a fence with an
    info string inside a longer fence does not close it."""
    found = md("See [the private\nnotes](gone1.md) and [n](\ngone2.md).\n\n"
               "[a [b [c]]](gone3.md) [![badge](gone4.png)](b.md)\n\n"
               "<a\n href=\"gone5.md\">x</a> <img src=gone6.png> <video src='gone7.mp4'>\n\n"
               "````\n```python\n[in](code.md)\n```\n````\n[x](gone8.md)\n")
    assert found == ["a/doc.md:2: gone1.md", "a/doc.md:3: gone2.md", "a/doc.md:5: gone3.md",
                     "a/doc.md:5: gone4.png", "a/doc.md:8: gone5.md", "a/doc.md:8: gone6.png",
                     "a/doc.md:8: gone7.mp4", "a/doc.md:15: gone8.md"], found


def t36_footnotes_and_parentheses_are_not_dangling():
    """FR-11 (gate L5): a footnote definition is not a link; a target may hold (...)."""
    files = {"a/doc.md": b"Text[^1] and [x](b(1).md).\n\n[^1]: some words here\n",
             "a/b(1).md": b""}
    assert ep.dangling_links(files, set(files)) == []


def a_dirty_public_work_tree_is_refused():
    """FR-10: an untracked or modified file in the public work tree -> refused."""
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        write_files(public, {"stray.txt": "x\n"})
        before = state(public)
        refused(export(tmp, private, "v0.1.0", public), "uncommitted")
        assert state(public) == before
        os.remove(os.path.join(public, "stray.txt"))
        ok(export(tmp, private, "v0.1.0", public))
        write_files(public, {"README.md": "edited\n"})
        next_release(private, "v0.2.0", {"igorlm/new.py": "x = 1\n"})
        before = state(public)
        refused(export(tmp, private, "v0.2.0", public), "uncommitted")
        refused(export(tmp, private, "v0.1.0", public), "uncommitted")   # even "already there"
        assert state(public) == before


def a_submodule_is_refused():
    """A gitlink (mode 160000) the export would take -> refused naming it."""
    with tempfile.TemporaryDirectory() as tmp:
        private = private_repo(tmp)
        head = git(private, "rev-parse", "HEAD")
        git(private, "update-index", "--add", "--cacheinfo", f"160000,{head},docs/sub")
        git(private, "commit", "-qm", "a submodule")
        git(private, "tag", "-f", "v0.1.0")
        public = public_repo(tmp)
        refused(export(tmp, private, "v0.1.0", public), "docs/sub", "submodule")


def a_public_main_without_an_export_tag_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        write_files(public, {"README.md": "hand-made\n"})
        git(public, "add", "-A")
        git(public, "commit", "-qm", "by hand")
        before = state(public)
        refused(export(tmp, private, "v0.1.0", public), "no export tag")
        assert state(public) == before


def a_public_main_with_a_non_export_commit_is_refused():
    """Gate M2: a commit on main that carries a never-exported path, even under an annotated
    v-tag (so main is "at the newest tag"), is not an export -> refused."""
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        ok(export(tmp, private, "v0.1.0", public))
        write_files(public, {".claude/CLAUDE.md": "agents\n"})
        git(public, "add", "-A")
        git(public, "commit", "-qm", "not an export")
        git(public, "tag", "-a", "v0.1.5", "-m", "forged")
        next_release(private, "v0.2.0", {"igorlm/new.py": "x = 1\n"})
        before = state(public)
        refused(export(tmp, private, "v0.2.0", public), "not exports")
        assert state(public) == before


def _poisoned_public(tmp):
    """Gate M2/N1: private r -> b (annotated v0.1.0) -> c (v0.2.0); a public repository with a
    depth-1 fetch of b (not the root, not the tag being exported) and main set to it."""
    private = private_repo(tmp, tag=None)
    next_release(private, "v0.1.0", {"igorlm/b.py": "b = 1\n"})
    git(private, "tag", "-f", "-a", "-m", "private tag", "v0.1.0")
    next_release(private, "v0.2.0", {"igorlm/c.py": "c = 1\n"})
    public = public_repo(tmp)
    git(public, "fetch", "-q", "--depth=1", "file://" + private,
        "refs/tags/v0.1.0:refs/tags/v0.1.0")
    git(public, "update-ref", "refs/heads/main", "v0.1.0^{commit}")
    git(public, "reset", "-q", "--hard")
    return private, public


def a_shallow_public_repo_is_refused():
    """Gate M2/N2: a shallow fetch brings one private commit without its root -> refused as
    shallow (the private-history probe alone does not see it)."""
    with tempfile.TemporaryDirectory() as tmp:
        private, public = _poisoned_public(tmp)
        before = state(public)
        refused(export(tmp, private, "v0.2.0", public), "is a shallow repository")
        assert state(public) == before


def a_public_main_with_a_missing_parent_is_refused():
    """Gate N1: the same, with the shallow marker removed (history incomplete): the foreign
    commit check fails closed."""
    with tempfile.TemporaryDirectory() as tmp:
        private, public = _poisoned_public(tmp)
        os.remove(os.path.join(public, ".git", "shallow"))
        before = state(public)
        refused(export(tmp, private, "v0.2.0", public), "incomplete")
        assert state(public) == before


def an_untagged_commit_below_an_export_tag_is_refused():
    """Gate N5: a clean commit that no export tag names, under an annotated v-tag -> refused."""
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        ok(export(tmp, private, "v0.1.0", public))
        write_files(public, {"NOTES.md": "clean but not an export\n"})
        git(public, "add", "-A")
        git(public, "commit", "-qm", "untagged")
        write_files(public, {"NOTES.md": "again\n"})
        git(public, "commit", "-qam", "tagged")
        git(public, "tag", "-a", "v0.1.5", "-m", "forged")
        untagged = git(public, "rev-parse", "--short=12", "main^")
        next_release(private, "v0.2.0", {"igorlm/new.py": "x = 1\n"})
        before = state(public)
        refused(export(tmp, private, "v0.2.0", public), "not exports", untagged)
        assert state(public) == before


def another_object_format_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        private = private_repo(tmp)
        public = public_repo(tmp, "public", "-b", "main", "--object-format=sha256")
        refused(export(tmp, private, "v0.1.0", public), "sha256")


def a_public_repo_holding_private_history_is_refused():
    """A clone of the private repo (or the private repo itself) given as --public -> refused."""
    with tempfile.TemporaryDirectory() as tmp:
        private = private_repo(tmp)
        clone = os.path.join(tmp, "clone")
        git(tmp, "clone", "-q", private, clone)
        for public in (clone, private):
            before = state(public)
            refused(export(tmp, private, "v0.1.0", public), "private")
            assert state(public) == before


def the_public_head_must_be_on_the_default_branch():
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp, "public", "-b", "dev")
        refused(export(tmp, private, "v0.1.0", public), "main", "dev")


def the_public_repo_must_exist_for_a_real_export():
    with tempfile.TemporaryDirectory() as tmp:
        private = private_repo(tmp)
        missing = os.path.join(tmp, "nowhere")
        refused(export(tmp, private, "v0.1.0", missing), "git init -b main")
        assert not os.path.exists(missing)
        plain = os.path.join(tmp, "plain")
        os.makedirs(plain)
        refused(export(tmp, private, "v0.1.0", plain), "not a git repository")


def a_bad_or_missing_tag_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        refused(export(tmp, private, "0.1.0", public), "v<MAJOR>.<MINOR>.<PATCH>")
        refused(export(tmp, private, "v9.9.9", public), "v9.9.9")


def the_dry_run_writes_nothing_and_lists_the_export():
    """FR-9 --dry-run (Task 3.3's input): the file list, counts per top-level directory, the
    binary files and the would-be tree id; nothing written, even into an existing repo; the
    tree id is the one the real export then makes."""
    with tempfile.TemporaryDirectory() as tmp:
        private = private_repo(tmp)
        missing = os.path.join(tmp, "not-yet")
        r = export(tmp, private, "v0.1.0", missing, "--dry-run")
        ok(r)
        assert not os.path.exists(missing)
        for path in EXPORTED:
            assert f"\n  {path}" in r.stdout, (path, r.stdout)
        assert "docs/private.md" not in r.stdout.split("excluded")[0]
        assert "  docs/  1\n" in r.stdout and "  (top level)  2\n" in r.stdout, r.stdout
        assert "binary files (1):\n  assets/logo.png" in r.stdout, r.stdout
        public = public_repo(tmp)
        before = state(public)
        dry = export(tmp, private, "v0.1.0", public, "--dry-run")
        ok(dry)
        assert state(public) == before
        tree = [line.split()[-1] for line in dry.stdout.splitlines() if line.startswith("tree ")]
        ok(export(tmp, private, "v0.1.0", public))
        assert tree == [git(public, "rev-parse", "main^{tree}")], (tree, dry.stdout)


def the_dry_run_reports_every_refusal():
    """A dry run that would be refused says so (exit 1) and still prints the list."""
    with tempfile.TemporaryDirectory() as tmp:
        files = private_files(**{"newdir/file.py": "x = 1\n",
                                 "docs/guide.md": f"see {SECRET}\n"})
        private = private_repo(tmp, files=files)
        r = export(tmp, private, "v0.1.0", os.path.join(tmp, "none"), "--dry-run")
        refused(r, "newdir/file.py", f"docs/guide.md:1: {SECRET_RULE}", "would refuse")
        assert "\n  README.md" in r.stdout, r.stdout


def the_push_command_is_printed_never_run():
    """FR-9, D-O4: with an origin that points nowhere reachable the export still succeeds (it
    never contacts a remote) and prints the push; without origin it names the remote to add."""
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp)
        r = export(tmp, private, "v0.1.0", public)
        ok(r)
        assert f"git -C {public} remote add origin https://github.com/example-org/Project.git" \
            in r.stdout, r.stdout
        other = public_repo(tmp, "other")
        git(other, "remote", "add", "origin", "https://github.invalid/example-org/Project.git")
        r = export(tmp, private, "v0.1.0", other)
        ok(r)
        assert "remote add" not in r.stdout, r.stdout
        assert f"git -C {other} push origin main v0.1.0" in r.stdout, r.stdout
        assert git(other, "for-each-ref", "refs/remotes") == "", "the export fetched"


def a_bare_public_repo_gets_the_commit_and_tag():
    with tempfile.TemporaryDirectory() as tmp:
        private, public = private_repo(tmp), public_repo(tmp, "bare", "--bare", "-b", "main")
        ok(export(tmp, private, "v0.1.0", public))
        assert tree_files(public) == EXPORTED
        assert git(public, "cat-file", "-t", "v0.1.0") == "tag"


TESTS = [t24_the_most_specific_entry_wins, t24_a_glob_stays_inside_one_path_segment,
         t24_compiled_python_is_never_selected, t25_an_unclassified_path_is_reported,
         t24_bad_lists_are_refused, t24_an_exclude_that_matches_nothing_is_reported,
         t26_first_export_is_one_root_commit_with_the_public_identity,
         t26_private_history_never_reaches_the_public_repo,
         t27_a_second_export_is_one_commit_on_the_first, t28_executable_bits_are_kept,
         t29_the_same_tag_gives_the_same_tree, t30_a_missing_or_empty_denylist_is_refused,
         t31_a_denylisted_value_is_refused_where_it_is,
         t32_the_message_and_the_identity_are_scrubbed, t32_a_placeholder_identity_is_refused,
         t32_a_bad_public_json_is_refused, t33_a_diverged_public_main_is_refused,
         t34_a_re_export_is_idempotent_or_refused,
         t34_an_older_version_than_the_last_export_is_refused, t35_a_symlink_is_refused,
         t35_a_private_file_in_the_selection_is_refused,
         t25_an_unclassified_path_refuses_the_export, t36_a_dangling_markdown_link_is_refused,
         t36_the_link_check_reads_markdown_links_only,
         t36_a_link_that_climbs_out_of_the_repo_is_dangling,
         t36_wrapped_nested_and_html_links_are_checked,
         t36_footnotes_and_parentheses_are_not_dangling, a_submodule_is_refused,
         a_public_main_without_an_export_tag_is_refused,
         a_public_main_with_a_non_export_commit_is_refused, a_shallow_public_repo_is_refused,
         a_public_main_with_a_missing_parent_is_refused,
         an_untagged_commit_below_an_export_tag_is_refused,
         another_object_format_is_refused,
         a_dirty_public_work_tree_is_refused, a_public_repo_holding_private_history_is_refused,
         the_public_head_must_be_on_the_default_branch,
         the_public_repo_must_exist_for_a_real_export, a_bad_or_missing_tag_is_refused,
         the_dry_run_writes_nothing_and_lists_the_export, the_dry_run_reports_every_refusal,
         the_push_command_is_printed_never_run, a_bare_public_repo_gets_the_commit_and_tag]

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
