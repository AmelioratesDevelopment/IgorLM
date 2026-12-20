"""clew_state — the ONE interpretation of clew's on-disk registry and reply state.

Shared by the daemon (server.py), the bash and clew gates (hooks on system python3) and the
test suites, so "which repo is this", "is it indexed", "how stale is it" and "did this call
find anything" each have exactly one answer. STDLIB ONLY: the gates import it without the
venv.

WHY IT EXISTS (2026-10-07/09):
    Defect A — clew-mcp's query tools build on their own: an ABSENT index of a git root
    gets a background WHOLE-repository first build (clew 1.0.39 mcp_server/server.py
    _auto_refresh / _await_first_build), and there is no flag to stop it. clew_digest on
    a never-indexed repo therefore indexed it as a side effect. The only safe place to
    refuse is BEFORE anything is spawned, which needs a side-effect-free "is it indexed"
    answer: clew's own registry, targets.json.
    Defect B — a not-built index reports stale:true with exists:false and NO staleness
    axis, and was described as "0 source file(s) changed … schema/code mismatch".

COUPLING: targets.json is clew's private format (verified against clew 1.0.39: a dict
slug -> {db_path, repo_path, slug | name, derived}). Every read FAILS CLOSED — anything
unreadable means "not indexed", because a wrong "indexed" causes a build and a wrong
"not indexed" only causes a loud refusal.

BUILDING (2026-11-16, feature_clew_index_build): IgorLM may build an index, but only
through an explicit `clew_build` call on a root that passes `build_eligible` — the ONE
rule for "may this root be built". It is decided here, without starting clew, so the
daemon's tool and its spawn guard ask the same question. `IGORLM_CLEW_BUILD=never`
restores the old contract; `build_mode` is the one place that reads it.

Two more rules joined after the 2026-11-16 spike on clew-trace 1.3.0. `doxygen_ready` is the
ONE machine prerequisite: clew needs a system doxygen with sqlite3 support for every build.
`_index_health` is the ONE "is this index usable" rule: clew can report a build as done
that indexed no file, so `classify_status` has a `partial` state for an empty or partial
index. No question ever repairs one (`refresh_args("partial")` is None).
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import re
import shutil
import sys
from collections.abc import Mapping

from igorlm.hostos import paths as hostpaths    # a path as this system compares and roots it
from igorlm.hostos import tools as hosttools    # a program as this system names and starts it

STATES = ("current", "not_built", "data", "schema_older", "schema_newer", "code", "unknown",
          "partial")

Verdict = collections.namedtuple(
    "Verdict", "indexed slug db_path built_sub_indexes reason")
# One search row clew_digest may dossier instead of a name clew missed (FR-18).
Candidate = collections.namedtuple("Candidate", "name kind file tier")
# One identity of an ambiguous dossier (FR-19): what `qualified=` takes, and where it is.
Signature = collections.namedtuple("Signature", "qualified file line")
# build_eligible's answer. `ok`: the root may be built. `root`: the canonical repo root
# ('' when none could be derived). `reason`: why not — or, when ok, a note worth showing
# ('' when there is none). `files`: the files `_repo_files` counts (tracked, plus untracked
# and not ignored, outside dot directories), None when they could not be counted. `code`:
# one of BUILD_CODES; "indexed" is not an error for the caller.
Eligibility = collections.namedtuple("Eligibility", "ok root reason files code")
BUILD_CODES = ("ok", "unusable", "relative", "missing", "protected", "not_repo",
               "indexed", "large")

BUILD_MODES = ("explicit", "never")     # IGORLM_CLEW_BUILD (D-B6); default explicit
# D-B12 (2026-11-16): the limit stays 5,000. Measured cost on the spike host: about a
# minute per 2,000 source files, and 4 to 9 minutes and 2 to 5 GB of memory near 5,000.
BUILD_MAX_FILES = 5000
BUILD_COUNT_TIMEOUT = 10                # seconds allowed to the one `git ls-files`
# Variables that would point `git -C <root>` at some other repository.
_GIT_REDIRECTS = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR")

# doxygen_ready's answer (FR-15). `ok`: clew can build on this machine. `exe`: the resolved
# executable ('' when none resolved). `reason`: '' when ok, else what is wrong plus the whole
# instruction. `code`: one of DOXYGEN_CODES.
Doxygen = collections.namedtuple("Doxygen", "ok exe reason code")
DOXYGEN_CODES = ("ok", "missing", "no_sqlite3", "unusable")
DOXYGEN_TAG = "GENERATE_SQLITE3"        # what clew's own probe looks for (doxygen.py)
DOXYGEN_PROBE_TIMEOUT = 10              # seconds allowed to the one `doxygen -g -`

# build_reply's reading of ONE index(action='refresh') reply (FR-12). `verdict`: one of
# BUILD_VERDICTS. `detail`: one line worth showing (clew's own error text for "error").
# The figures are what the reply shows, each None when absent or unconvertible:
# `duration_ms`, `files_in_scope` and `indexed_files` as ints, `package_version` as clew's
# version string.
BuildReply = collections.namedtuple(
    "BuildReply", "verdict detail duration_ms package_version files_in_scope indexed_files")
BUILD_VERDICTS = ("unreadable", "error", "no_build", "built", "empty", "partial")
BUILD_REPLY_SHOWN = 300                 # chars of an unreadable reply kept in the detail


def state_home():
    """clew's per-user state root, resolved exactly as clew does (state.py:182-187):
    $CLEW_STATE_HOME, else $XDG_STATE_HOME/clew, else ~/.local/state/clew. An empty
    variable counts as unset, as it does in clew."""
    override = os.environ.get("CLEW_STATE_HOME")
    if override:
        return os.path.expanduser(override)
    xdg = os.environ.get("XDG_STATE_HOME")
    base = os.path.expanduser(xdg) if xdg else os.path.join(
        os.path.expanduser("~"), ".local", "state")
    return os.path.join(base, "clew")


def _registry():
    """targets.json as a dict, or None if missing/unreadable/not a dict."""
    try:
        with open(os.path.join(state_home(), "targets.json")) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _entries(reg):
    """(slug, entry) pairs that carry a usable repo_path and db_path — the rest are
    skipped, never trusted."""
    for slug, e in (reg or {}).items():
        if (isinstance(e, dict) and isinstance(e.get("repo_path"), str)
                and isinstance(e.get("db_path"), str)):
            yield slug, e


def _canon(path):
    return os.path.realpath(os.path.expanduser(path))


def repo_root(path):
    """The repo root of any path inside it: the nearest ancestor holding `.git` (a
    directory, or a worktree's file) or `.clew.yaml`; a file's directory first; else the
    path itself. The ONE rule: clew_digest derives its root with it and the clew gate names
    the same root in its redirect (feature_offset_gaps_round2 FR-3.3)."""
    p = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(p):
        p = os.path.dirname(p)
    cur = p
    while True:
        if os.path.exists(os.path.join(cur, ".git")) or os.path.exists(
                os.path.join(cur, ".clew.yaml")):
            return cur
        nxt = os.path.dirname(cur)
        if nxt == cur:
            return p
        cur = nxt


def _same_repo(entry, canon):
    """Entry's repo_path equals `canon` after realpath; an unusable path (embedded NUL,
    …) is simply not a match — lookup never raises."""
    try:
        return hostpaths.same(_canon(entry["repo_path"]), canon)
    except (TypeError, ValueError, OSError):
        return False


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _find(root) -> tuple[str | None, Verdict | None, str]:
    """(canon, verdict, why) for `root`: the indexed Verdict, else None with the plain
    reason it is not indexed (no remedy in it). `canon` is None for an unusable path."""
    try:
        canon = _canon(root)
    except (TypeError, ValueError, OSError):
        return None, None, f"unusable repo path {root!r}"
    reg = _registry()
    if reg is None:
        return canon, None, (f"{canon} is not indexed (clew registry "
                             f"{os.path.join(state_home(), 'targets.json')} missing or "
                             "unreadable)")
    mine = [(s, e) for s, e in _entries(reg) if _same_repo(e, canon)]
    if not mine:
        return canon, None, f"{canon} is not indexed by clew (no registry entry)"
    built = [(s, e) for s, e in mine if _isfile(e["db_path"])]
    if not built:
        return canon, None, (f"{canon} is registered with clew but has no clew.db (a "
                             "build never finished), so it is not indexed")
    return canon, _verdict_of(built), ""


def _verdict_of(built: list) -> Verdict:
    """The indexed Verdict of a root's built registry entries: the whole-repo entry when
    there is one, with the names of its built sub-indexes."""
    whole = [x for x in built if not x[1].get("name")]
    slug, entry = (whole or built)[0]
    subs = frozenset(e["name"] for _, e in built if isinstance(e.get("name"), str)
                     and e["name"])
    return Verdict(True, entry.get("slug") or slug, entry["db_path"], subs, "")


def _not_indexed(why: str, canon: str) -> str:
    """A not-indexed reason with the explicit build call (build_remedy) after it."""
    return f"{why} — {build_remedy(canon)}, or use clew directly"


def lookup(root):
    """Verdict for `root`: indexed iff a registry entry's repo_path equals it (both sides
    realpath'd) AND that entry's clew.db exists — exactly when clew answers without
    building. Never raises. `built_sub_indexes` names the built split sub-indexes of the
    root (in practice {"first-party"}); `reason` says why not, and names the explicit
    build call (build_remedy), when indexed is False."""
    canon, verdict, why = _find(root)
    if verdict is not None:
        return verdict
    return Verdict(False, "", "", frozenset(),
                   why if canon is None else _not_indexed(why, canon))


def built_count():
    """How many registry entries have a clew.db on disk (doctor's clew line)."""
    return sum(1 for _, e in _entries(_registry()) if _isfile(e["db_path"]))


def _isfile(path):
    try:
        return os.path.isfile(path)
    except (TypeError, ValueError):
        return False


# Where clew-trace 1.3.0 keeps one target's build files (read on the 2026-11-16 live run
# from its mcp_server/state.py target_for and doxygen.py): <state home>/targets/<slug>/,
# the slug being `<basename>-<sha1(resolved repo path)[:6]>`, or `<slug>.<name>` for a
# sub-index. COUPLING: this is clew's private layout, like targets.json. IgorLM uses it
# only to NAME a stopped build's leftover doxygen database (D-B13), never to delete it.
DOXYGEN_DB = os.path.join("clew.doxygen", "sqlite3", "doxygen_sqlite3.db")


def _target_slug(root) -> str:
    """clew's directory name for the whole-repo index of `root`, or '' when `root` is
    not an absolute path (or cannot be encoded, which clew itself would fail on)."""
    if not isinstance(root, str) or not hostpaths.absolute(root):
        return ""
    try:
        real = os.path.realpath(root)              # clew: Path(repo).resolve()
        digest = hashlib.sha1(real.encode("utf-8")).hexdigest()[:6]
    except (OSError, ValueError):                  # a NUL byte; UnicodeEncodeError
        return ""
    return f"{os.path.basename(real)}-{digest}"


def doxygen_db_path(root) -> str:
    """Where clew's doxygen writes its sqlite database while building `root` as a whole
    repository, whether or not the file exists; '' when no path can be derived. A killed
    build leaves no registry entry, so this follows clew's naming rule, not targets.json."""
    slug = _target_slug(root)
    return os.path.join(state_home(), "targets", slug, DOXYGEN_DB) if slug else ""


def doxygen_db_paths(root) -> list[str]:
    """The doxygen sqlite databases that exist for `root`: the whole-repo one first, then
    one per sub-index directory (`<slug>.<name>`), sorted by path. Never raises.

    A whole-repo directory of ANOTHER checkout whose basename is `<slug>.<something>`
    would also match `<slug>.*`; clew's slugs carry no marker that tells the two apart.
    The caller only names files (D-B13), so such a match is a wrong name, never a wrong
    delete."""
    slug = _target_slug(root)
    if not slug:
        return []
    targets = os.path.join(state_home(), "targets")
    subs = glob.glob(os.path.join(glob.escape(targets), glob.escape(slug) + ".*",
                                  DOXYGEN_DB))
    return [p for p in [os.path.join(targets, slug, DOXYGEN_DB)] + sorted(subs)
            if _isfile(p)]


# ---- building an index (feature_clew_index_build) --------------------------------------
def build_mode() -> str:
    """`explicit` (default: an index is built only by a `clew_build` call) or `never`
    (the pre-2026-11-16 contract). The ONE read of IGORLM_CLEW_BUILD; anything else it
    holds counts as the default."""
    mode = os.environ.get("IGORLM_CLEW_BUILD", "").strip().lower()
    return mode if mode in BUILD_MODES else "explicit"


def build_max_files() -> int:
    """The file count (`_repo_files`) above which a build needs allow_large=True (FR-4):
    IGORLM_CLEW_BUILD_MAX_FILES, else BUILD_MAX_FILES. Not a positive integer means the
    default."""
    try:
        limit = int(os.environ.get("IGORLM_CLEW_BUILD_MAX_FILES", ""))
    except ValueError:
        return BUILD_MAX_FILES
    return limit if limit > 0 else BUILD_MAX_FILES


def build_args(force: bool = False) -> dict:
    """index() arguments of a build: clew's refresh, which builds an absent index. With
    `force` it is the REPAIR of a degraded index (FR-17): a plain refresh does not rebuild
    an index clew already has. A new dict per call, so a caller may add to it."""
    args: dict = {"action": "refresh"}
    if force:
        args["force"] = True
    return args


def build_remedy(root: str | None = None) -> str:
    """The ONE sentence that says how an unindexed repo gets built. It names `clew_build`,
    or clew's own index call under IGORLM_CLEW_BUILD=never (that wording is the old
    contract's, unchanged). `root` None: the caller does not know the root."""
    if build_mode() == "never":
        target = f", target={root!r}" if root else ""
        return ("IgorLM never builds an index — build it explicitly with clew "
                f"index(action='refresh'{target})")
    return f"build it with clew_build(target={root!r})" if root else (
        "build it with clew_build(target=<the repo root>)")


def repair_remedy(root: str | None = None) -> str:
    """The ONE sentence that says how a degraded (empty or partial) index is rebuilt: the
    forced `clew_build`, or clew's own forced refresh under IGORLM_CLEW_BUILD=never.
    `root` None: the caller does not know the root."""
    if build_mode() == "never":
        return "rebuild it with clew index(action='refresh', force=True)"
    target = repr(root) if root else "<the repo root>"
    return f"rebuild it with clew_build(target={target}, force=True)"


def _protected(root: str) -> str:
    """What makes the canonical `root` unbuildable whatever it holds — the filesystem
    root, the home directory, or an ancestor of it — or '' (D-B4: a dotfiles repo in ~
    would otherwise index the whole home). Compared after realpath + normcase, and the
    filesystem-root test is `dirname(p) == p`, so it holds for `C:\\` as for `/`."""
    if os.path.dirname(root) == root:
        return "the filesystem root"
    home = os.path.expanduser("~")
    if not hostpaths.absolute(home) or os.path.dirname(home) == home:    # unset, or HOME=""
        return "not provably outside the home directory (the home directory is unknown)"
    home, root = os.path.normcase(os.path.realpath(home)), os.path.normcase(root)
    if root == home:
        return "the home directory"
    try:
        holds_home = os.path.commonpath([root, home]) == root
    except ValueError:                      # different drives: not an ancestor
        holds_home = False
    return "an ancestor of the home directory" if holds_home else ""


def _repo_files(root: str, git: str) -> int | None:
    """How many files under `root` clew would look at, as nearly as git can say without
    starting clew: tracked files plus untracked ones that are not ignored (clew's scope is
    the whole repo, not the index), minus every path with a component that starts with a
    dot (clew skips dot directories). One bounded `git ls-files`. Not filtered by file
    type: clew's list of source extensions is clew's. So it OVERSTATES what clew indexes
    (measured 2026-11-16: 250 counted, 117 indexed), which errs on the side of asking.

    Returns:
        The count, or None when it cannot be counted (no git, not a work tree, a timeout,
        any failure). NO such file is None too: it says nothing about the size of what a
        `.clew.yaml` there would make clew index.
    """
    import subprocess       # here, not at module level: the gates import this module
    env = {k: v for k, v in os.environ.items() if k not in _GIT_REDIRECTS}
    # A name is resolved as this system starts programs (hosttools.find: PATH; on Windows a
    # `git.cmd` counts, and Git for Windows' own folder when git is not on PATH). A path is
    # taken as given.
    exe = git if os.path.dirname(git) else hosttools.find(git)
    if not exe:
        return None
    cmd = [exe, "-C", root, "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    try:
        done = subprocess.run(cmd, env=env, check=False, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              timeout=BUILD_COUNT_TIMEOUT)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    # A set: an unmerged path is listed once per stage.
    paths = {p for p in done.stdout.split(b"\0")
             if p and not any(part.startswith(b".") for part in p.split(b"/"))}
    return len(paths) or None


def _refused(code: str, reason: str, root: str = "",
             files: int | None = None) -> Eligibility:
    return Eligibility(False, root, reason, files, code)


def _build_root(target: str) -> Eligibility:
    """The checks that need no file count: an absolute, existing path whose repo root is
    not protected, holds a repo marker and is not already indexed. `ok` here means "go on
    to count"; its reason is the note for a registered root whose build never finished."""
    path = os.path.expanduser(target)
    if not hostpaths.absolute(path):     # on Windows `\\x` and `C:x` too: the daemon's drive
        return _refused("relative", f"{target!r} is not an absolute path")
    if not os.path.exists(path):
        return _refused("missing", f"{path} does not exist")
    root = _canon(repo_root(_canon(path)))      # judged by where a symlink points
    protected = _protected(root)
    if protected:
        return _refused("protected", f"{root} is {protected}, which is never built (an "
                        "index of it would cover far more than one repository)", root)
    if not any(os.path.exists(os.path.join(root, m)) for m in (".git", ".clew.yaml")):
        return _refused("not_repo", f"{root} is not a repository root (no .git and no "
                        ".clew.yaml in it or in any parent directory)", root)
    if lookup(root).indexed:
        return _refused("indexed", f"{root} is already indexed by clew", root)
    unfinished = any(_same_repo(e, root) for _, e in _entries(_registry()))
    note = (f"{root} is registered with clew but has no clew.db (a build never "
            "finished); this build replaces it") if unfinished else ""
    return Eligibility(True, root, note, None, "ok")


def build_eligible(target: str, max_files: int | None = None, git: str = "git",
                   count: bool = True) -> Eligibility:
    """May the repo holding `target` be built? The ONE rule (FR-2, D-B4, D-B12). It reads
    the filesystem and clew's registry and runs at most one bounded `git ls-files`; it
    writes nothing, never starts clew and never raises.

    Args:
        target: any path inside the repo; `~` is expanded. It must be absolute.
        max_files: the size limit to apply, or None to apply none (the caller allowed a
            large build). With a limit, a root over it OR one whose files cannot be
            counted is refused as "large".
        git: the git executable to count with.
        count: False skips the file count (`files` is None) when no limit is passed,
            for a caller that only needs the verdict.

    Returns:
        Eligibility(ok, root, reason, files, code). Not ok when the target is not an
        absolute existing path ("relative", "missing", "unusable"); its repo root is `/`,
        the home directory or an ancestor of it ("protected"); the root holds neither
        `.git` nor `.clew.yaml` ("not_repo"); it is already indexed ("indexed" — not an
        error); or it is over `max_files` ("large", the reason states the count).
    """
    try:
        base = _build_root(target)
        if not base.ok:
            return base
        if max_files is None and not count:
            return base
        if max_files is None:
            return base._replace(files=_repo_files(base.root, git))
        files, reason = size_refusal(base.root, max_files, git)
        if not reason:
            return base._replace(files=files)
        return _refused("large", reason, base.root, files)
    except (TypeError, ValueError, OSError) as e:
        return _refused("unusable", f"unusable build target {target!r} "
                        f"({type(e).__name__})")


def size_refusal(root: str, max_files: int, git: str = "git") -> tuple[int | None, str]:
    """The size question on its own (FR-4): (files, reason) for the repository root
    `root`, the reason '' when its file count is within `max_files`. Over the limit, or
    uncountable, the reason states the count and names allow_large=True. `build_eligible`
    asks it for a first build; `clew_build` asks it directly before a repair, whose root
    is already indexed. One bounded `git ls-files`; never raises."""
    try:
        files = _repo_files(root, git)
        within = files is not None and files <= max_files
    except (TypeError, ValueError, OSError):
        files, within = None, False
    if within:
        return files, ""
    size = (f"the files of {root} cannot be counted (git ls-files failed or "
            f"listed none), so it is treated as over the limit of {max_files}"
            if files is None else
            f"{root} has {files} files (tracked, plus untracked and not "
            f"ignored), over the limit of {max_files}")
    return files, f"{size}; pass allow_large=True to build it anyway"


def _doxygen_instruction() -> str:
    """The ONE text that says how to make a machine able to build (FR-15)."""
    return ("clew needs a system doxygen built with sqlite3 support for every build, "
            "Python-only repos included. Install it (`sudo apt install doxygen` on "
            "Debian/Ubuntu; on Windows the official installer from "
            "https://www.doxygen.nl/download.html, unverified), check it with "
            f"`doxygen -g - | grep {DOXYGEN_TAG}`, and make sure doxygen is on the PATH of "
            "the IgorLM daemon (restart the daemon after changing PATH)")


def _not_ready(code: str, what: str, exe: str = "") -> Doxygen:
    return Doxygen(False, exe, f"{what} — {_doxygen_instruction()}", code)


def _resolve_doxygen(doxygen: str, path: str | None) -> str:
    """The executable `doxygen` names, or ''. A path is taken as given. A name is looked
    for in the directories PATH names and nowhere else: an empty entry means the current
    directory to a shell, and Windows searches the current directory before PATH unasked;
    a `doxygen` lying there must never be found, let alone run."""
    if os.path.dirname(doxygen):            # a path, not a name: PATH does not apply
        return shutil.which(doxygen) or ""
    if path is None:
        path = os.environ.get("PATH", os.defpath)
    for folder in (p for p in path.split(os.pathsep) if p):
        found = hosttools.program(folder, doxygen)
        if not found and os.path.splitext(doxygen)[1]:      # `doxygen.exe`, named in full
            found = shutil.which(os.path.join(folder, doxygen))
        if found:
            return found
    return ""


def _stop_probe(proc) -> None:
    """End a probe that outlived its limit, and whatever it started (hostprocs.stop_tree:
    it was started as a tree of its own). Bounded; never raises."""
    import subprocess
    from igorlm.hostos import procs as hostprocs    # here: the gates import this module
    try:
        hostprocs.stop_tree(proc)
    except OSError:
        pass                                # already gone
    try:
        proc.communicate(timeout=2)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass


def _probe(argv: list[str]) -> tuple[int, bytes] | None:
    """(exit status, stdout) of one bounded probe process, or None when it cannot be run or
    does not finish within DOXYGEN_PROBE_TIMEOUT (it and whatever it started are then
    stopped). Its stdin is closed and its stderr dropped."""
    import subprocess       # here, not at module level: the gates import this module
    from igorlm.hostos import procs as hostprocs
    try:
        proc = hostprocs.start_tree(argv, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    try:
        out, _ = proc.communicate(timeout=DOXYGEN_PROBE_TIMEOUT)
        return proc.returncode, out
    except (OSError, ValueError, subprocess.SubprocessError):
        _stop_probe(proc)
        return None


def _doxygen_output(exe: str) -> bytes | None:
    """What `<exe> -g -` prints (clew's own probe), or None when it cannot be run or does
    not finish within DOXYGEN_PROBE_TIMEOUT. The exit status is not judged: clew reads only
    the output."""
    got = _probe([exe, "-g", "-"])
    return None if got is None else got[1]


def doxygen_ready(doxygen: str = "doxygen", path: str | None = None,
                  probe: bool = True) -> Doxygen:
    """Can clew build an index on this machine? The ONE prerequisite rule (FR-15): clew
    1.3.0 needs a system doxygen with sqlite3 support for every build, and finds it
    through the PATH of the process that starts clew-mcp. It installs nothing, starts at
    most one bounded process and never raises.

    Args:
        doxygen: the executable's name, or a path to it.
        path: the PATH to resolve a name on; None means this process's own, which is the
            one the clew child is given. Empty entries are ignored.
        probe: True runs `<exe> -g -` (bounded by DOXYGEN_PROBE_TIMEOUT) and looks for
            GENERATE_SQLITE3 in its output, as clew does. False only resolves the
            executable: no process is started (for a caller on a query path).

    Returns:
        Doxygen(ok, exe, reason, code). `code` is "ok"; "missing" (nothing executable
        resolves); "no_sqlite3" (it runs but does not print the tag); or "unusable" (it
        could not be run, or did not finish in time). When not ok, `reason` says what is
        wrong and carries the whole instruction.
    """
    try:
        if not isinstance(doxygen, str):
            raise TypeError("doxygen must be a str")
        exe = _resolve_doxygen(doxygen, path)
        if not exe:
            return _not_ready("missing", f"no executable {doxygen!r} was found on the "
                              "PATH of the IgorLM daemon")
        if not probe:
            return Doxygen(True, exe, "", "ok")
        out = _doxygen_output(exe)
        if out is None:
            return _not_ready("unusable", f"{exe} could not be run, or did not answer "
                              f"`-g -` within {DOXYGEN_PROBE_TIMEOUT:g}s", exe)
        if DOXYGEN_TAG.encode() not in out:
            return _not_ready("no_sqlite3", f"{exe} was built without sqlite3 support "
                              f"(`{exe} -g -` does not print {DOXYGEN_TAG})", exe)
        return Doxygen(True, exe, "", "ok")
    except (TypeError, ValueError, AttributeError, OSError) as e:
        return _not_ready("unusable", f"unusable doxygen setting {doxygen!r} "
                          f"({type(e).__name__})")


def query_refusal(root: str, doxygen: str = "doxygen", path: str | None = None) -> str:
    """Why a QUESTION about `root` cannot be answered from an index, and what to do — the
    ONE text clew_digest and clew_explore show for an unindexed root (FR-9). '' when the
    root is indexed.

    A root `clew_build` may build is told that call; when doxygen does not resolve, the
    install instruction comes with it, so nobody is sent to a call that will refuse
    (FR-15). A root it may not build is told why, and is not told the call. Under
    IGORLM_CLEW_BUILD=never it is `lookup`'s reason, the old contract's wording.

    It reads the registry and the filesystem and resolves doxygen on `path` (None: this
    process's PATH). It starts no process, counts no file and never raises.
    """
    canon, verdict, why = _find(root)
    if verdict is not None:
        return ""
    if canon is None:
        return why
    if build_mode() == "never":
        return _not_indexed(why, canon)
    eligible = build_eligible(canon, count=False)
    if not eligible.ok and eligible.code != "indexed":
        return f"{why}, and clew_build cannot build it: {eligible.reason} — use clew directly"
    reason = _not_indexed(why, canon)
    ready = doxygen_ready(doxygen, path, probe=False)
    if not ready.ok:
        reason += f". clew_build will refuse until doxygen is installed: {ready.reason}"
    return reason


def _axes(status):
    stale = status.get("staleness")
    return {x.get("axis") for x in (stale if isinstance(stale, list) else [])
            if isinstance(x, dict)}


def _block(status, key) -> dict:
    """A top-level block of a status reply when it is a dict, else {}."""
    value = status.get(key)
    return value if isinstance(value, dict) else {}


def _as_int(value) -> int | None:
    """An int from clew's value: clew 1.3.0 sends its counts as STRINGS ("117"). An int
    is accepted too; anything else (a bool, a float, "many", None) is None."""
    if _is_int(value):
        return value
    text = value.strip() if isinstance(value, str) else ""
    if text.isascii() and text.isdigit() and len(text) <= 18:    # int() cannot raise
        return int(text)
    return None


def _index_health(status) -> str:
    """Is the index this status describes usable? The ONE rule (FR-16), read when a build
    ends and on every later question: '' (healthy), 'partial' or 'empty'.

    It reads three things and nothing else, at the paths clew-trace 1.3.0 sends them
    (verified 2026-11-16): `coverage.indexed_files` and `diagnostics.doxygen`, top-level
    blocks whose values are strings, and the `partial` axis of `staleness`, a key a
    healthy index does not have at all.

    Empty: no indexed file (`"0"`, or 0), or doxygen failed (a healthy build says "ran").
    Partial: clew marks the index `partial` and it is not empty. An absent key or block, or
    a value that does not convert, counts as healthy: a missing field must never turn a
    working index into a warning. A status that says no index exists is not judged here:
    that is `not_built`, not an empty index. Never raises.
    """
    if not isinstance(status, dict) or status.get("exists") is False:
        return ""
    indexed = _as_int(_block(status, "coverage").get("indexed_files"))
    if indexed == 0 or _block(status, "diagnostics").get("doxygen") == "failed":
        return "empty"
    return "partial" if "partial" in _axes(status) else ""


def _health_detail(status, health: str) -> str:
    """classify_status's detail for a degraded index: empty or partial, and why."""
    if health != "empty":
        return "the index is PARTIAL: clew marks it partial, so it covers only some of the code"
    why = []
    if _as_int(_block(status, "coverage").get("indexed_files")) == 0:
        why.append("clew indexed no file")
    if _block(status, "diagnostics").get("doxygen") == "failed":
        why.append("doxygen failed during the build")
    return f"the index is EMPTY: {' and '.join(why)}"


def classify_status(status):
    """(state, detail) from an index(action='status') reply. One of STATES.

    Read REGARDLESS of the `stale` flag (clew computes stale as `not exists or
    build_version != expected or changed > 0`, so the code axis never sets it).
    Precedence: code > schema_newer > schema_older > partial > data > not_built >
    unknown > current — the unfixable states first, and a forced schema rebuild covers
    data. `partial` is an EMPTY or partial index (_index_health): it comes after
    schema_older, whose forced refresh repairs it too, and before data, because a plain
    refresh does not. An index that does not exist is never partial."""
    if not isinstance(status, dict) or not isinstance(status.get("stale"), bool):
        return "unknown", "unreadable index status reply"
    axes = _axes(status)
    bv, ev = status.get("build_version"), status.get("expected_build_version")
    versions = _is_int(bv) and _is_int(ev)
    changed = status.get("source_changed_files")
    changed = changed if _is_int(changed) else 0
    code = status.get("code") if isinstance(status.get("code"), dict) else {}
    if "code" in axes or code.get("matches_source") is False:
        return "code", "the clew server process predates its own source (code mismatch)"
    if versions and bv > ev:
        return "schema_newer", f"index built by clew build {bv}, server expects {ev}"
    if versions and bv < ev:
        return "schema_older", f"index built by clew build {bv}, server expects {ev}"
    health = _index_health(status)
    if health:
        return "partial", _health_detail(status, health)
    if "data" in axes or changed > 0:
        newest = status.get("newest_changed_source")
        return "data", (f"{changed} source file(s) changed"
                        + (f" (newest {newest})" if newest else ""))
    if status.get("exists") is False:
        return "not_built", "clew reports no database for this target (a build never finished)"
    if status["stale"]:
        return "unknown", "clew says stale but names no cause"
    return "current", "current"


def _unreadable(text) -> BuildReply:
    shown = text[:BUILD_REPLY_SHOWN] if isinstance(text, str) else type(text).__name__
    return BuildReply("unreadable", f"unreadable reply: {shown}", None, None, None, None)


def _reply_figures(reply: dict, status: dict) -> tuple:
    """(duration_ms, package_version, files_in_scope, indexed_files) as the reply shows
    them. clew sends the counts as strings; the duration is the build's own
    (`status.refresh.duration_ms`), else the call's (`duration_ms` of the reply)."""
    duration = _as_int(_block(status, "refresh").get("duration_ms"))
    if duration is None:
        duration = _as_int(reply.get("duration_ms"))
    version = _block(status, "code").get("package_version")
    return (duration, version if isinstance(version, str) else None,
            _as_int(_block(status, "scope").get("files_in_scope")),
            _as_int(_block(status, "coverage").get("indexed_files")))


def build_reply(text, is_error: bool = False) -> BuildReply:
    """What ONE index(action='refresh') reply says about a build. The one reader (FR-12).
    Pure, and it never raises: anything it cannot read is "unreadable", never "built".

    Shapes verified on clew-trace 1.3.0 (2026-11-16): a failure is NOT a protocol error but
    a JSON body `{"ok": false, "error": …}`; a success is `{ok, built, status{…}, tools,
    duration_ms, target, action}`; a refresh that found nothing to do has `built: false`.

    Args:
        text: the reply's text body.
        is_error: the protocol-error flag of the reply. It makes the reply unreadable; it
            is never read as the build's own success or failure.

    Returns:
        BuildReply. `verdict` is "unreadable" (a protocol error, not a JSON object, no
        boolean `ok`, no boolean `built`, or a built reply without a `status` object);
        "error" (`ok: false`; `detail` is clew's `error` text); "no_build" (`built:
        false`: this call built nothing); or, for `built: true`, what `_index_health`
        says of its status: "built", "empty" or "partial".
    """
    reply = None if is_error else _json_dict(text)
    if reply is None or not isinstance(reply.get("ok"), bool):
        return _unreadable(text)
    status = _block(reply, "status")
    figures = _reply_figures(reply, status)
    if not reply["ok"]:
        error = reply.get("error")
        detail = error if isinstance(error, str) and error else text[:BUILD_REPLY_SHOWN]
        return BuildReply("error", detail, *figures)
    built = reply.get("built")
    if built is False:
        return BuildReply("no_build", "clew built nothing on this call", *figures)
    if built is not True or not isinstance(reply.get("status"), dict):
        return _unreadable(text)
    health = _index_health(status)
    detail = _health_detail(status, health) if health else "built"
    return BuildReply(health or "built", detail, *figures)


def refresh_args(state):
    """index() arguments that fix `state`, or None when no refresh can (or should).
    `partial` is None on purpose: its repair is a forced whole-repository rebuild, and no
    question may start one."""
    if state == "data":
        return {"action": "refresh"}
    if state == "schema_older":
        return {"action": "refresh", "force": True}     # clew's own notice prescribes it
    return None


def freshness_note(state, detail, job_state, job_detail=""):
    """The note an answer carries for `state` ('' when current). job_state is the
    background refresh's outcome: done | failed | running | none."""
    if state == "current":
        return ""
    if state in ("data", "schema_older"):
        what = "stale" if state == "data" else "older than this clew server"
        if job_state == "done":
            return f"(clew index was {what} — {detail} — refreshed before answering) "
        if job_state == "failed":
            return (f"⚠ clew index is {what} ({detail}) and the refresh failed "
                    f"({job_detail or 'no detail'}); answered from the STALE index. ")
        if job_state == "running":
            return (f"⚠ clew index is {what} ({detail}); a refresh is running in the "
                    "background — answered from the STALE index; re-ask shortly for "
                    "current results. ")
        return f"⚠ clew index is {what} ({detail}) — answered from the STALE index. "
    if state == "schema_newer":
        return (f"⚠ clew index is NEWER than the clew server reading it ({detail}); a "
                "refresh cannot fix that (it re-stamps the same version) — upgrade or "
                "restart clew. Answers may be missing whole layers. ")
    if state == "code":
        return (f"⚠ {detail}; a refresh cannot fix that — restart the clew client. "
                "Answers may describe old code. ")
    if state == "not_built":
        remedy = build_remedy()
        return f"⚠ clew index is NOT BUILT ({detail}). {remedy[:1].upper()}{remedy[1:]}. "
    if state == "partial":
        remedy = repair_remedy()
        return (f"⚠ clew index is DEGRADED ({detail}); answers may be missing most or all "
                f"of the code. {remedy[:1].upper()}{remedy[1:]}. ")
    return f"⚠ clew index freshness unknown ({detail}) — answers may describe old code. "


def found(tool, text):
    """Did this clew reply carry evidence? Parsed, never substring-matched (a
    multi-subject dossier reports `"found": 0`, a COUNT, which '"found": false' misses).
    dossier: `found` true or a count > 0; a single hit carries no `found` key at all and
    is recognised by its subject_kind/file. search: `count` > 0, else non-empty results.
    Not JSON, not an object, '' or any other tool: False."""
    try:
        d = json.loads(text)
    except (TypeError, ValueError):
        return False
    if not isinstance(d, dict):
        return False
    if tool == "dossier":
        if "found" in d:
            f = d["found"]
            return f is True or (_is_int(f) and f > 0)
        return bool(d.get("subject_kind") or d.get("file"))
    if tool == "search":
        n = d.get("count")
        if _is_int(n):
            return n > 0
        return bool(isinstance(d.get("results"), list) and d["results"])
    return False


# ---- name resolution and co-dossier helpers (feature_igorlm_share_boost, Phase B) ----
# clew_digest resolves a name clew's dossier missed (FR-18), expands an ambiguous dossier
# (FR-19), retries a zero-hit search word by word (FR-20) and co-dossiers what a question
# needs beyond its subject (D-8). Reply shapes recorded 2026-10-19 from clew-trace 1.0.39
# (tests/fixtures/clew_replies.json): search rows carry name/kind/file, a class's name
# qualified with `::`; an ambiguous dossier is a FOUND dossier of its first identity plus
# `candidates` ({qualified, file, line_start}), capped at 8 with the true count in
# candidates_limited.total_available; a zero-hit search of several words has token_hits.

# The row kinds clew's dossier can follow; file, typedef and enumeration rows are already
# everything the index holds (clew search's own contract).
FOLLOWABLE_KINDS = frozenset({"function", "variable", "macro", "class", "struct", "union",
                              "config"})
TIERS = ("exact", "case", "suffix", "contains", "close")
CLOSE_RATIO = 0.8                       # difflib ratio of the "close spelling" tier
_QUAL_SPLIT = re.compile(r"::|->|\.")
_TEMPLATE = re.compile(r"<[^<>]*>")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STOPWORDS = frozenset(
    "the and for with from into onto what where which when who whom how why does did "
    "this that these those there their then than are was were has have had not but its "
    "about over under all any each".split())


def _json_dict(text):
    """A reply's JSON object, or None."""
    try:
        d = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return None
    return d if isinstance(d, dict) else None


def _list(d, key):
    """d[key] when it is a list, else []."""
    value = d.get(key)
    return value if isinstance(value, list) else []


def last_component(name):
    """The last `::` / `->` / `.` component of a name."""
    return _QUAL_SPLIT.split(name)[-1]


def normalize_subject(name):
    """Tries for a name clew's dossier missed, in order: the name without call parentheses
    (and their arguments), template arguments, pointer sigils and backticks; then its last
    `::` / `.` / `->` component. Each once; [] for a non-string or nothing left."""
    if not isinstance(name, str):
        return []
    base = re.sub(r"\(.*\)\s*$", "", name.strip().strip("`"), flags=re.S)
    while _TEMPLATE.search(base):
        base = _TEMPLATE.sub("", base)
    base = base.strip("&* \t")
    return list(dict.fromkeys(t for t in (base, last_component(base)) if t))


def _close(a, b):
    import difflib                      # lazily: the bash gate imports this module
    return difflib.SequenceMatcher(None, a, b).ratio() >= CLOSE_RATIO


def _tier(row_name, base, last):
    """The TIERS rank of a search row's name against a missed name (FR-18), or None."""
    row_last, want = last_component(row_name).lower(), last.lower()
    checks = (("exact", lambda: row_name == base),
              ("case", lambda: row_name.lower() == base.lower()),
              ("suffix", lambda: row_last == want),
              ("contains", lambda: want in row_name.lower()),
              ("close", lambda: _close(row_last, want)))
    return next((tier for tier, hit in checks if hit()), None)


def _rows(search_text):
    """A search reply's result rows that carry a string name, or []."""
    d = _json_dict(search_text)
    return [r for r in _list(d, "results") if isinstance(r, dict)
            and isinstance(r.get("name"), str)] if d else []


def rank_candidates(search_text, name):
    """The followable rows of a search reply ranked against a missed `name` (FR-18):
    exact, then case-insensitive, then qualified-suffix (the last component), then
    contains, then a close spelling; clew's row order within a tier; each identity
    (name, kind, file) once."""
    tries = normalize_subject(name)
    if not tries:
        return []
    out = {}
    for r in _rows(search_text):
        tier = _tier(r["name"], tries[0], tries[-1]) \
            if r.get("kind") in FOLLOWABLE_KINDS else None
        key = (r["name"], r.get("kind"), r.get("file") or "")
        if tier and key not in out:
            out[key] = Candidate(*key, tier)
    return sorted(out.values(), key=lambda c: TIERS.index(c.tier))


def pick_resolution(candidates, top=3):
    """(chosen, tied) from ranked candidates: the best tier when it holds at most `top`,
    else nothing chosen and that whole tier as the tie (FR-18)."""
    if not candidates:
        return [], []
    best = [c for c in candidates if c.tier == candidates[0].tier]
    return (best, []) if len(best) <= top else ([], best)


def file_rows(search_text, n=5):
    """The file names a search reply lists (its `file` rows), at most n (EC-B3)."""
    return [r["name"] for r in _rows(search_text) if r.get("kind") == "file"][:n]


def spelling_query(name):
    """A search text for a misspelt name: the leading 3 letters of its two longest word
    parts (snake_case / camelCase, 3+ letters), in written order; '' when it has none."""
    tries = normalize_subject(name)
    words = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", tries[-1]) if tries else []
    parts = [w for w in words if len(w) >= 3]
    keep = sorted(sorted(range(len(parts)), key=lambda i: -len(parts[i]))[:2])
    return " ".join(parts[i][:3].lower() for i in keep)


def _found_single(dossier_text):
    """A FOUND single-subject dossier reply as a dict, else None."""
    d = _json_dict(dossier_text)
    single = d is not None and "results" not in d
    return d if single and found("dossier", dossier_text) else None


def _signature(c):
    return Signature(str(c.get("qualified") or ""), str(c.get("file") or ""),
                     c.get("line_start"))


def _same_name(d):
    """(identities, shown): the dossier's `candidates` whose last component is its
    subject's (case-insensitive), and how many candidates it showed."""
    want = last_component(str(d.get("subject") or "")).lower()
    cands = [c for c in _list(d, "candidates") if isinstance(c, dict)]
    return [_signature(c) for c in cands
            if last_component(str(c.get("qualified") or "")).lower() == want], len(cands)


def ambiguous_signatures(dossier_text):
    """(identities, primary, total) of a FOUND single dossier whose name several symbols
    share (FR-19): the same-name `candidates`, the one this reply describes (same file and
    first line), and how many clew says exist (its sample is capped at 8). The identities
    are [] when fewer than two share the name; ([], None, 0) for anything but a found
    single dossier."""
    d = _found_single(dossier_text)
    if d is None:
        return [], None, 0
    same, shown = _same_name(d)
    here = (d.get("file"), d.get("line_start"))
    primary = next((s for s in same if (s.file, s.line) == here), None)
    limited = (d.get("candidates_limited") or {}).get("total_available")
    total = limited if _is_int(limited) and len(same) == shown else len(same)
    return (same if len(same) > 1 else []), primary, max(total, len(same))


def known_identities(dossier_text):
    """(identities, total) a FOUND single dossier holds under its subject: the same-name
    candidates when there are several, else the one it describes; ([], 0) otherwise."""
    sigs, _, total = ambiguous_signatures(dossier_text)
    if sigs:
        return sigs, total
    d = _found_single(dossier_text)
    if d is None:
        return [], 0
    return [Signature(str(d.get("signature") or d.get("subject") or ""),
                      str(d.get("file") or ""), d.get("line_start"))], 1


def _identity_name(item):
    """What an identity is called: a Signature's qualified name, a Candidate's name."""
    return str(getattr(item, "qualified", None) or getattr(item, "name", None) or "")


def _file_parts(item):
    """An identity's file path as its segments ([] without one). hostpaths.shown gives
    the path one separator, whichever the index wrote it with on Windows."""
    return [p for p in hostpaths.shown(str(item.file or "")).split("/") if p]


def _own_words(item):
    """An identity's own words: every component of its name, its file's stem and each
    directory segment of its file's path, lowercased."""
    parts = _file_parts(item)
    stem = os.path.splitext(parts[-1])[0] if parts else ""
    words = _QUAL_SPLIT.split(_identity_name(item)) + [stem] + parts[:-1]
    return {w.lower() for w in words if w}


def _named_files(text):
    """The file names and paths a text writes (`ble_adv.c`, `ble/ble_adv.c`, `./x/y.py`),
    lowercased, without a leading `./` or a trailing full stop."""
    runs = (r.rstrip(".").lower().replace("\\", "/") for r in _PATHISH.findall(text))
    return {r[2:] if r.startswith("./") else r for r in runs if _is_file_name(r)}


def _names_file(item, files):
    """Does the text name this identity's file: by its file name or a path ending it, or by
    a longer path (absolute, `~/`, the checkout's) that ends with clew's repo-relative one?"""
    path = "/".join(_file_parts(item)).lower()
    return bool(path) and any(path == f or path.endswith("/" + f) or f.endswith("/" + path)
                              for f in files)


def _by_words(items, words):
    """The identities whose own words `words` hold, minus the words they all share."""
    own = [_own_words(i) for i in items]
    shared = set.intersection(*own) if own else set()
    return [i for i, w in zip(items, own) if (w - shared) & words]


def narrow_identities(items, text):
    """The identities `text` points at (FR-19; feature_offset_gaps_round2 FR-3.2): the ONE
    narrowing of an ambiguous dossier's Signatures and of a tie's search Candidates. First
    by file: the text names an identity's file by its name with the extension or by a path
    ending it, and that leaves some but not all of them (the words then narrow further
    within those). Else by word: a component of the identity's name (module, class), its
    file's stem or a directory segment of its path, written as a word; words every identity
    shares narrow nothing. [] when nothing narrows."""
    text = text or ""
    words = {w.lower() for w in _WORD.findall(text)}
    files = _named_files(text)
    by_file = [i for i in items if _names_file(i, files)]
    if by_file and len(by_file) < len(items):
        return _by_words(by_file, words) or by_file
    return _by_words(items, words)


def missing_subjects(dossier_text):
    """The names a LIST dossier ("dossiers") did not find, in its order; [] otherwise."""
    d = _json_dict(dossier_text)
    rows = _list(d, "results") if d and d.get("kind") == "dossiers" else []
    return [r["name"] for r in rows if isinstance(r, dict) and r.get("found") is False
            and isinstance(r.get("name"), str)]


def token_hits(search_text):
    """clew's per-token hit counts on a zero-hit search of several words, else {}."""
    d = _json_dict(search_text)
    hits = d.get("token_hits") if d else None
    return {k: v for k, v in hits.items() if _is_int(v)} if isinstance(hits, dict) else {}


def distinct_words(text, n=3, hits=None):
    """Up to n distinctive words of a search text for a per-word retry (FR-20): with
    clew's per-token counts (`hits`), the rarest that matched anything; else the longest.
    Never a stopword or a word under 3 letters; each once, as written."""
    words = [w for w in dict.fromkeys(_WORD.findall(text or ""))
             if len(w) >= 3 and w.lower() not in _STOPWORDS]
    if not hits:
        return sorted(words, key=len, reverse=True)[:n]       # stable: written order
    count = {w: hits.get(w, hits.get(w.lower())) or 0 for w in words}
    return sorted((w for w in words if count[w] > 0), key=count.get)[:n]


# A token of a question: `quoted`, or an identifier path (a::b, a->b, a.b) with optional ().
_Q_TOKEN = re.compile(r"`([^`\n]+)`|([A-Za-z_]\w*(?:(?:::|->|\.)[A-Za-z_]\w*)*)(\(\))?")
_FILE_EXTS = frozenset("c h cc cpp cxx hpp hh inl py pyi rs go js jsx mjs ts tsx java kt md txt "
                       "json yaml yml toml ini cfg conf env sh mk ld s S dts dtsi cmake proto csv "
                       "xml html css log lock rb php swift gradle bzl cu".split())
# A path in a question (a/b, ./x.c, dir/sub/f.py): masked before tokens are read, so neither
# it nor any of its directory parts becomes a symbol (M2). A question may write a path the
# Windows way (dir\sub\f.py), so `\` separates like `/`, on both systems: a question means
# the same wherever it is read, and one without a backslash reads exactly as before.
_PATH_RUN = re.compile(r"[\w.\-]*(?:[\\/][\w.\-]+)+")
# A run that may name a file or a path in a question (FR-3.2): `ble_adv.c`, `ble/ble_adv.c`.
_PATHISH = re.compile(r"[\w.\-]+(?:[\\/][\w.\-]+)*")
# "which functions call X?" and "what calls X?" ask for callers too (D5 of
# bug_bench_unverified_citations: the bench's callers tasks are worded that way). Only a
# generic noun may stand between: "which main calls report_data?" asks which identity of
# main does the calling, a question about main's callees.
_UPSTREAM_Q = re.compile(r"\b(callers?|who\s+(?:\w+\s+){0,2}calls?|called\s+(?:by|from)|"
                         r"(?:which|what)\s+(?:(?:other\s+)?(?:functions?|methods?|"
                         r"routines?|symbols?|code|places?|ones?)\s+)?(?:calls?|invokes?)|"
                         r"call\s+sites?|upstream|defined|declared|definition|where\s+is)\b",
                         re.I)
_DOWNSTREAM_Q = re.compile(r"\b(callees?|does|do|did|how|why|happens?|flow|trace|path|"
                           r"implement\w*|works?|behaviou?r|logic|steps?|downstream|body|"
                           r"inside|handles?|returns?|uses?)\b", re.I)


def _code_like(word):
    """snake_case, _private, CONST_NAME (an underscore beside a letter) or camelCase."""
    return bool(("_" in word and re.search(r"[A-Za-z]", word))
                or re.search(r"[a-z][A-Z]", word))


def _is_file_name(text):
    """Does `text` end in a known file extension (`server.py`, `run-tests.sh`)?"""
    head, _, ext = text.rpartition(".")
    return bool(head) and (ext in _FILE_EXTS or ext.lower() in _FILE_EXTS)


def _quoted_symbol(quoted):
    if _is_file_name(quoted.strip()):
        return None
    tries = normalize_subject(quoted)
    return tries[-1] if tries and _WORD.fullmatch(tries[-1]) else None


def _bare_symbol(token, parens):
    """The symbol an unquoted token names: itself when it looks like code; for a
    qualified token, its last component when that looks like code or the token clearly
    is (::, ->, ()), never a file name."""
    parts = _QUAL_SPLIT.split(token)
    if len(parts) == 1:
        return token if parens or _code_like(token) else None
    clear = bool(parens) or "::" in token or "->" in token
    if _is_file_name(token) or not (clear or _code_like(parts[-1])):
        return None
    return parts[-1]


def question_symbols(question, exclude=(), n=4):
    """Up to n symbol names a question writes as code (D-8): `quoted`, called (), or
    snake_case / _private / CONST_NAME / camelCase; file names and paths (quoted or not,
    extension included), plain words and `exclude` are skipped; each once, in written
    order."""
    skip, out = set(exclude), []
    for quoted, token, parens in _Q_TOKEN.findall(_PATH_RUN.sub(" ", question or "")):
        name = _quoted_symbol(quoted) if quoted else _bare_symbol(token, parens)
        if name and name not in skip and name not in out:
            out.append(name)
    return out[:n]


def wants_callees(question):
    """Would the subject's callee bodies help (D-8)? Yes for a "what does it do / how /
    trace" question, or one that is about neither callers nor a definition; no for a
    callers-only or definition-only one."""
    q = question or ""
    return bool(_DOWNSTREAM_Q.search(q)) or not _UPSTREAM_Q.search(q)


def callee_names(dossier_text, n=6):
    """A found single dossier's direct callees (D-8): resolved ones first, then the
    external ones clew could not place; each once, never the subject, at most n."""
    d = _found_single(dossier_text)
    if d is None:
        return []
    rows = [r for r in _list(d, "callees") + _list(d, "external_callees")
            if isinstance(r, dict)]
    names = [r.get("name") for r in rows]
    keep = [x for x in names if isinstance(x, str) and x and x != d.get("subject")]
    return list(dict.fromkeys(keep))[:n]


def neighbour_names(dossier_text):
    """A found single dossier's callers, callees and external callees, by the last
    component of their names (FR-3.2's second stage); an empty set for anything else."""
    d = _found_single(dossier_text)
    if d is None:
        return set()
    rows = _list(d, "callers") + _list(d, "callees") + _list(d, "external_callees")
    names = (r.get("name") for r in rows if isinstance(r, dict))
    return {last_component(n) for n in names if isinstance(n, str) and n}


# ---- clew line extents (bug_bench_unverified_citations Defect B) -------------------------
# doxygen 1.9.8 records the last definition of a Python file with bodyend = N + 1, and clew
# (1.0.39, 1.3.0 and 2.1.0 alike) passes it on as a dossier's `line_end` and as the raw end
# behind its body block's `total_lines`. The model cites `line_start-line_end` as told, and
# the evidence verifier rightly refuses line N + 1. clamp_extents is the ONE normaliser, run
# on every dossier and search reply at the clew session's choke point: an extent clew feeds
# the model for citation ends inside its file, counted as the verifier counts.
EXTENT_SCAN_BYTES = 32 * 1024 * 1024    # a larger file is not counted, and its extent stays
_COUNT_CHUNK = 1 << 20


def _is_line(value: object) -> bool:
    """A line number: an int (never a bool) of at least 1."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _count_lines(path: str, need: int) -> tuple[int, bool] | None:
    """(count, exact) for the file at `path`, counted as the evidence verifier counts (its
    newlines, plus an unterminated last line). Reading stops once `need` lines are seen: an
    extent ending there is inside the file, so `count` is then a lower bound (exact False).
    None when the file is larger than EXTENT_SCAN_BYTES."""
    count, last, size = 0, b"", 0
    with open(path, "rb") as f:
        while chunk := f.read(_COUNT_CHUNK):
            size += len(chunk)
            if size > EXTENT_SCAN_BYTES:
                return None
            count += chunk.count(b"\n")
            last = chunk[-1:]
            if count >= need:
                return count, False
    return count + (1 if last not in (b"", b"\n") else 0), True


def _file_lines(name: str, root: str, counts: dict, need: int) -> int | None:
    """The line count of the file a reply's `file` names, or a lower bound of at least
    `need` (all an extent ending at `need` must know); resolved under `root` (a realpath)
    and never outside it, symlinks followed. None when it is outside, missing or too large.
    `counts` keeps each name's (count, exact) for the rest of the reply."""
    known = counts.get(name, False)
    if known is False or (known is not None and not known[1] and known[0] < need):
        real = os.path.realpath(name if hostpaths.absolute(name) else os.path.join(root, name))
        inside = hostpaths.below(real, root) is not None
        known = _count_lines(real, need) if inside and os.path.isfile(real) else None
        counts[name] = known
    return None if known is None else known[0]


def _furthest(obj: dict) -> int:
    """The furthest line an object's extents reach (0 for none)."""
    ends = [obj.get("line_end"), obj.get("end_line")]
    start, total = obj.get("start_line"), obj.get("total_lines")
    if _is_line(start) and _is_line(total):
        ends.append(start + total - 1)
    return max((e for e in ends if _is_line(e)), default=0)


def _ends_past(obj: dict, start_key: str, end_key: str, n: int) -> bool:
    """Does the span start_key-end_key run past line `n`? A span that STARTS past it is a
    stale index, not the off-by-one, and is left for the verifier to refuse."""
    end, start = obj.get(end_key), obj.get(start_key)
    return _is_line(end) and end > n and (not _is_line(start) or start <= n)


def _clamp_extent(obj: dict, root: str, counts: dict) -> bool:
    """Clamp one object's `line_end` and `end_line` to its file's line count, and its body
    `total_lines` to the clamped real end; `line_start` and `start_line` are never touched
    (clew 2.1.0 sets line_start to the declaration line). True when something changed."""
    name, need = obj.get("file"), _furthest(obj)
    if not isinstance(name, str) or not name or not need:
        return False
    n = _file_lines(name, root, counts, need)
    if n is None or n < 1 or n >= need:          # unknown, empty, or every extent inside
        return False
    changed = False
    for start_key, end_key in (("line_start", "line_end"), ("start_line", "end_line")):
        if _ends_past(obj, start_key, end_key, n):
            obj[end_key], changed = n, True
    start, total = obj.get("start_line"), obj.get("total_lines")
    if _is_line(start) and _is_line(total) and start <= n < start + total - 1:
        obj["total_lines"], changed = n - start + 1, True
    return changed


def _clamp_tree(node: object, root: str, counts: dict) -> bool:
    """Clamp every object in a parsed reply, at any depth; True when something changed."""
    changed = False
    if isinstance(node, dict):
        changed = _clamp_extent(node, root, counts)
        children = list(node.values())
    elif isinstance(node, list):
        children = node
    else:
        return False
    for child in children:
        changed = _clamp_tree(child, root, counts) or changed
    return changed


def clamp_extents(text: str, root: str) -> str:
    """A clew `dossier` or `search` reply with every line extent ending inside its file.

    For each object carrying a string `file` resolved under `root`: `line_end` and
    `end_line` are clamped to the file's line count, and a body's `total_lines` to the
    clamped real end (start_line + total_lines - 1). `line_start` is never touched.

    Args:
        text: the reply text, as clew-mcp returned it.
        root: the repository root the session was opened on.

    Returns:
        `text` itself, byte for byte, when nothing changes, when it is not JSON, and when a
        file is outside the root, missing or unreadable; otherwise the reply re-serialised
        as clew writes it (indent 2, non-ASCII kept). It never raises: any error leaves the
        reply untouched, so the normaliser can never fail a clew call.
    """
    try:
        if not (isinstance(text, str) and isinstance(root, str) and root
                and ('"line_end"' in text or '"end_line"' in text)):
            return text
        real_root = os.path.realpath(root)
        if not os.path.isdir(real_root):
            return text
        doc = json.loads(text)
        if not _clamp_tree(doc, real_root, {}):
            return text
        return json.dumps(doc, indent=2, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001 — fail soft by contract: the reply goes on untouched
        try:
            print(f"igorlm: clew extents left as clew gave them ({type(e).__name__}: "
                  f"{e})"[:200], file=sys.stderr)
        except (OSError, ValueError):
            pass                                # a broken stderr never fails the call
        return text


# ---- the clew IgorLM is tested with, and the versions a bench run records --------------
# The user's update of 2026-11-25: IgorLM targets the latest clew. An older clew-trace
# still works (it is never refused) but doctor, the setup checklist and clew_build say so
# with the upgrade command. No clew installed behaves as before: nothing is said.
CLEW_MCP_NAME = "clew-mcp"
CLEW_DIST = "clew-trace"
CLEW_TESTED = "2.1.0"
CLEW_UPGRADE = f"pipx install --force '{CLEW_DIST}=={CLEW_TESTED}'"
_VERSION_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")
_PYTHON_NAME = re.compile(r"python[\d.]*(?:\.exe)?", re.I)
# Where a venv (or a system prefix) keeps its dist-info: POSIX lib and lib64, Debian's
# dist-packages, and Windows.
_SITE_DIRS = (("lib", "python*", "site-packages"), ("lib64", "python*", "site-packages"),
              ("lib", "python3", "dist-packages"), ("local", "lib", "python*", "dist-packages"),
              ("Lib", "site-packages"))
_ASK_VERSION = f"import importlib.metadata as m; print(m.version({CLEW_DIST!r}))"


def find_clew_mcp(env: Mapping[str, str] | None = None) -> str:
    """Where clew-mcp is, by the ONE detection order (feature_clew_index_build FR-1):
    $IGORLM_CLEW_MCP when set (taken as given, never second-guessed), else the clew-mcp
    program in ~/.local/bin (pipx's default on both systems; `clew-mcp.exe` on Windows:
    hosttools.program), else `clew-mcp` on PATH. With none of them, the default path: the
    one the "not found" message names. `env`: the environment to read (None: this
    process's)."""
    env = os.environ if env is None else env
    override = env.get("IGORLM_CLEW_MCP")
    if override is not None:
        return override
    home = env.get("HOME") or env.get("USERPROFILE") or os.path.expanduser("~")
    folder = os.path.join(home, ".local", "bin")
    default = os.path.join(folder, hosttools.exe_name(CLEW_MCP_NAME))
    found = hosttools.program(folder, CLEW_MCP_NAME)
    if not found:
        found = shutil.which(CLEW_MCP_NAME, path=env.get("PATH", os.defpath))
        # ... named as hosttools names a program (which() answers `clew-mcp.EXE` on Windows)
        found = found and (hosttools.program(os.path.dirname(found), CLEW_MCP_NAME) or found)
    return found or default


_LAUNCHER_SCAN = 1024       # the bytes before a launcher's archive that may hold its `#!` line


def _launcher_shebang(script: str) -> bytes:
    """The `#!` line a Windows console-script launcher carries, or b''. pip writes such a
    program (`clew-mcp.exe`) as a launcher, then the line `#!<the venv's python>`, then a
    zip archive holding `__main__.py`; the launcher itself reads the line that way: the
    bytes right before the archive. Anything else (no archive, no line) is b''."""
    import zipfile          # here, not at module level: the gates import this module
    try:
        with zipfile.ZipFile(script) as z:
            start = min((i.header_offset for i in z.infolist()), default=0)
        with open(script, "rb") as f:
            f.seek(max(0, start - _LAUNCHER_SCAN))
            before = f.read(min(start, _LAUNCHER_SCAN))
    except (OSError, ValueError, zipfile.BadZipFile):
        return b""
    at = before.rfind(b"#!")
    return before[at:] if at >= 0 else b""


def _shebang_python(script: str) -> str:
    """The absolute interpreter path a script names: on its `#!` line, or, for a Windows
    console-script launcher, on the `#!` line it carries before its archive (there the
    path is quoted when it holds a space). '' for any other binary, an `env` shebang and
    a relative path."""
    with open(script, "rb") as f:
        head = f.read(512)
    if not head.startswith(b"#!"):
        head = _launcher_shebang(script)
    line = head[2:].split(b"\n", 1)[0].decode("utf-8", "replace").strip()
    if line.startswith('"'):
        exe = line[1:].split('"', 1)[0]
    else:
        words = line.split()
        exe = words[0] if words else ""
    return exe if hostpaths.absolute(exe) and os.path.basename(exe) != "env" else ""


def _dist_info_version(venv: str) -> str | None:
    """The one clew-trace version whose dist-info lies in `venv`'s site-packages, or None
    (none there, or several that disagree)."""
    found = set()
    for parts in _SITE_DIRS:
        for info in glob.glob(os.path.join(glob.escape(venv), *parts,
                                           "clew_trace-*.dist-info")):
            found.add(_metadata_version(info))
    found.discard(None)
    return found.pop() if len(found) == 1 else None


def _metadata_version(info: str) -> str | None:
    """The Version: field of a dist-info's METADATA, else the version in its name."""
    try:
        with open(os.path.join(info, "METADATA"), encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("Version:"):
                    return line.split(":", 1)[1].strip() or None
                if not line.strip():
                    break                       # the headers end at the first blank line
    except OSError:
        pass
    name = os.path.basename(info)[len("clew_trace-"):-len(".dist-info")]
    return name if _VERSION_RE.match(name) else None


def _asked_version(python: str) -> str | None:
    """The fallback: clew's own interpreter asked, isolated (-I), for its clew-trace
    version. Only an executable whose name is a python is ever run, bounded."""
    if not (python and _PYTHON_NAME.fullmatch(os.path.basename(python))
            and os.access(python, os.X_OK)):
        return None
    got = _probe([python, "-I", "-c", _ASK_VERSION])
    if got is None or got[0] != 0:
        return None
    text = got[1].decode("utf-8", "replace").strip()
    return text if _VERSION_RE.match(text) else None


# clew_version's answers, keyed by the script and the stat of where it points: doctor and
# every clew_build call ask, and the fallback may start a bounded python. A reinstall
# changes the stat and is read again; an unreadable version is never kept.
_VERSIONS: dict = {}


def clew_version(clew_mcp: str) -> str | None:
    """The clew-trace version of the clew-mcp at `clew_mcp`, or None when it cannot be read.

    The dist-info beside its venv first: the venv its `#!` line names, then the one its
    real path lies in (a pipx ~/.local/bin link). Failing that, the shebang's python is
    asked through importlib.metadata. No clew, a binary, an odd argument: None, never an
    error. Remembered per script until the file it points at changes.
    """
    try:
        if not isinstance(clew_mcp, str) or not clew_mcp or not os.path.isfile(clew_mcp):
            return None
        st = os.stat(clew_mcp)
        key = (clew_mcp, os.path.realpath(clew_mcp), st.st_mtime_ns, st.st_size)
        if key not in _VERSIONS:
            found = _read_clew_version(clew_mcp)
            if found is None:
                return None                     # not kept: a probe that timed out may answer
            _VERSIONS[key] = found
        return _VERSIONS[key]
    except (OSError, ValueError):
        return None


def _read_clew_version(clew_mcp: str) -> str | None:
    """clew_version's reading, uncached (it may raise OSError)."""
    python = _shebang_python(clew_mcp)
    venvs = [os.path.dirname(os.path.dirname(p))
             for p in (python, os.path.realpath(clew_mcp)) if p]
    for venv in dict.fromkeys(venvs):
        found = _dist_info_version(venv)
        if found:
            return found
    return _asked_version(python)


def doxygen_version(doxygen: str = "doxygen", path: str | None = None) -> str | None:
    """`doxygen --version`'s version, for the doxygen clew would build with (resolved as
    doxygen_ready resolves it), or None when it is missing, fails or says no version.
    Bounded; never raises."""
    try:
        if not isinstance(doxygen, str):
            return None
        exe = _resolve_doxygen(doxygen, path)
        got = _probe([exe, "--version"]) if exe else None
        if got is None or got[0] != 0:
            return None
        words = got[1].decode("utf-8", "replace").split()
        return words[0] if words and _VERSION_RE.match(words[0]) else None
    except (OSError, ValueError, TypeError):
        return None


def _version_key(version: object) -> tuple[int, int, int] | None:
    match = _VERSION_RE.match(version.strip()) if isinstance(version, str) else None
    return tuple(int(x or 0) for x in match.groups()) if match else None


def clew_older(version: object) -> bool:
    """Is `version` a readable clew-trace version older than CLEW_TESTED? An unknown
    version is not judged older: there is nothing to say about it."""
    key = _version_key(version)
    return key is not None and key < _version_key(CLEW_TESTED)


def version_warning(version: object) -> str:
    """The one sentence an older clew earns ('' otherwise). It ends with the command, and it
    never refuses anything: the clew tools still run on an older clew."""
    if not clew_older(version):
        return ""
    return (f"clew-trace {version} is older than {CLEW_TESTED}, the clew IgorLM is tested "
            f"with; the clew tools still run, but upgrade it: {CLEW_UPGRADE}")


def upgrade_note(clew_mcp: str) -> str:
    """version_warning for the clew installed at `clew_mcp`; '' for a tested clew, an
    unreadable version and no clew at all."""
    return version_warning(clew_version(clew_mcp))
