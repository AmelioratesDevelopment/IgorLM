#!/usr/bin/env python3
"""Repo-shape guarantees: the layout later tasks assume, the license we promised,
and the de-branding rule (NFR-3) enforced mechanically rather than by review."""
import ast
import functools
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tools.release import archive, scrub  # noqa: E402

PILOT_CONFIG = "tools/release/release.pilot.json"

# The canonical SPDX MIT text (https://spdx.org/licenses/MIT.html). LICENSE must be exactly this,
# word for word, with only the copyright-holder line filled in (feature_claude_code_plugin T-25).
SPDX_COPYRIGHT = "Copyright (c) <year> <copyright holders>"
SPDX_MIT = f"""MIT License

{SPDX_COPYRIGHT}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
COPYRIGHT_LINE = "Copyright (c) 2026 Blake Azuela"     # the one line that differs from SPDX_MIT
SHIPPED_MIT = SPDX_MIT.replace(SPDX_COPYRIGHT, COPYRIGHT_LINE)   # what LICENSE must say
NOT_STANDARD = "LICENSE is not the standard MIT text"


def _flat(text):
    """The words of `text` with every run of whitespace made one space."""
    return " ".join(text.split())


def _license_problems(text):
    """How LICENSE text differs from SPDX_MIT with COPYRIGHT_LINE filled in, compared word for
    word after whitespace normalisation (feature_claude_code_plugin T-25, re-scoped 2026-11-24:
    the project is released under plain MIT, so any added, removed or changed word is a
    problem). The title and the copyright line are also named on their own."""
    lines = [line.strip() for line in text.strip().splitlines()]
    problems = []
    if not lines or lines[0] != "MIT License":
        problems.append("LICENSE is not MIT")
    if COPYRIGHT_LINE not in lines:
        problems.append("LICENSE lacks copyright line")
    if _flat(text) != _flat(SHIPPED_MIT):
        problems.append(NOT_STANDARD)
    return problems


def license_is_mit():
    p = os.path.join(ROOT, "LICENSE")
    assert os.path.isfile(p), "LICENSE missing"
    with open(p, encoding="utf-8") as f:
        problems = _license_problems(f.read())
    assert not problems, "; ".join(problems)


# The negative cases each make one edit to the shipped text.
EXTRA_CLAUSE = SHIPPED_MIT + "\nAttribution. Any copy must credit the original author.\n"


def t25_the_licence_check_wants_plain_mit():
    """T-25 (re-scoped 2026-11-24): the licence check fails on an MIT text with a clause added
    to it, and passes on the shipped plain MIT licence (license_is_mit)."""
    problems = _license_problems(EXTRA_CLAUSE)
    assert problems == [NOT_STANDARD], problems


WARRANTY = 'THE SOFTWARE IS PROVIDED "AS IS"'
COMMONS_CLAUSE = SHIPPED_MIT.replace(WARRANTY, "Commons Clause: no selling.\n\n" + WARRANTY)
ALTERED_GRANT = SHIPPED_MIT.replace("sublicense, and/or sell", "")


def t25_an_inserted_clause_is_not_plain_mit():
    """T-25: any sentence added anywhere fails, not only one that says "Attribution"."""
    assert COMMONS_CLAUSE != SHIPPED_MIT, "the clause was not inserted"
    problems = _license_problems(COMMONS_CLAUSE)
    assert problems == [NOT_STANDARD], problems


def t25_an_altered_grant_is_not_plain_mit():
    """T-25: a grant with rights taken out of it fails."""
    assert ALTERED_GRANT != SHIPPED_MIT, "the grant was not altered"
    problems = _license_problems(ALTERED_GRANT)
    assert problems == [NOT_STANDARD], problems


def t25_reflowed_plain_mit_passes():
    """T-25: only the words count, so a re-wrapped copy of the standard text passes."""
    body = " ".join(SHIPPED_MIT.split("\n", 3)[3].split())
    reflowed = f"MIT License\n\n  {COPYRIGHT_LINE}\n\n" + body.replace(", ", ",\n\t")
    assert reflowed != SHIPPED_MIT, "the text was not re-wrapped"
    problems = _license_problems(reflowed)
    assert problems == [], problems


def layout_exists():
    for d in ("igorlm", "igorlm/gates", "bin", "assets", "systemd", "docs", "tests"):
        assert os.path.isdir(os.path.join(ROOT, d)), f"missing directory: {d}"
    # TODO.md is private (feature_open_source_release OD-13): the public clone has none.
    assert os.path.isfile(os.path.join(ROOT, "run-tests.sh")), "missing file: run-tests.sh"
    assert os.access(os.path.join(ROOT, "run-tests.sh"), os.X_OK), "run-tests.sh not executable"


def _public_selection():
    """What the public export would take from this checkout: every tracked or new (not
    ignored) path, classified by tools/release/public.txt (FR-8)."""
    with open(os.path.join(ROOT, archive.PUBLIC_LIST_PATH), encoding="utf-8") as f:
        plist = archive.parse_public_list(f.read())
    return archive.select_public(archive.worktree_paths(ROOT), plist)


def _private_checkout(root=ROOT):
    """Whether `root` is the private repository: it tracks the pilot config or the denylist,
    which the public clone never does (public.txt). A directory on disk is no sign: Claude Code
    writes an ignored .claude/settings.local.json into any checkout it runs in."""
    paths = set(archive.worktree_paths(root))
    return PILOT_CONFIG in paths or scrub.DENYLIST_PATH in paths


@functools.lru_cache(maxsize=1)
def _checkout_rules():
    return scrub.checkout_rules(ROOT)[0]


def names_a_machine(line):
    """Whether scrub.py's rules for this checkout (the generic ones, plus the private denylist
    in the private repository) find anything in `line`. The laptop suites use it for their own
    files, in place of the BANNED regex this module used to hold."""
    return bool(_checkout_rules().scan_text("line", line))


def a_public_clone_with_claude_settings_is_not_the_private_checkout():
    """A public clone where Claude Code ran (an ignored .claude/settings.local.json) is public;
    tracking the pilot config makes a checkout private."""
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        os.makedirs(os.path.join(tmp, ".claude"))
        for rel, text in ((".gitignore", ".claude/settings.local.json\n"),
                          (".claude/settings.local.json", "{}\n"), ("README.md", "x\n")):
            with open(os.path.join(tmp, rel), "w") as f:
                f.write(text)
        subprocess.run(["git", "-C", tmp, "init", "-q"], check=True, env=env, timeout=60)
        assert _private_checkout(tmp) is False
        os.makedirs(os.path.join(tmp, "tools", "release"))
        with open(os.path.join(tmp, PILOT_CONFIG), "w") as f:
            f.write("{}\n")
        assert _private_checkout(tmp) is True


def every_path_is_classified_for_the_public_repo():
    """FR-8, Task 2.2: every tracked path is an include or an exclude decision of public.txt,
    and the private-only files (the denylist, the pilot config, .claude/) are excludes. In the
    private checkout every exclude entry must match a path (a mistyped exclude would export
    the file it meant to hide); the public clone has none of the excluded paths."""
    sel = _public_selection()
    where = archive.PUBLIC_LIST_PATH
    assert sel.unclassified == [], f"classify these paths in {where}: {sel.unclassified}"
    for private in (scrub.DENYLIST_PATH, PILOT_CONFIG, "TODO.md"):
        assert private not in sel.files, f"{private} would be exported"
    assert not any(p.startswith(".claude/") for p in sel.files), ".claude/ would be exported"
    if _private_checkout():
        assert sel.unused_excludes == [], f"exclude entries in {where} match nothing: " \
                                          f"{sel.unused_excludes}"


def no_machine_specific_identifiers():
    """T-41, FR-15, EC-25: scrub.py finds nothing in what the export would ship, file contents
    (text and binary) and path names, this file and scrub.py's own sources included. The private
    checkout must carry the denylist; the public clone runs the generic rules alone."""
    if _private_checkout():
        assert os.path.isfile(os.path.join(ROOT, scrub.DENYLIST_PATH)), \
            f"the private checkout lacks {scrub.DENYLIST_PATH}"
    res = scrub.scan_checkout(ROOT)
    print(f"  identifier scan: {res.mode}, {res.files} files")
    assert res.denylist or not _private_checkout(), "the private denylist has no entries"
    sel = set(_public_selection().files)
    for own in ("tools/release/scrub.py", "tests/test_scrub.py", "tests/test_repo_layout.py"):
        assert own in sel, f"the identifier scan skips {own}"
    assert not res.findings, ("forbidden identifiers in the public selection (open each "
                              "location; the rule id names the rule, never the value):\n"
                              + "\n".join(str(f) for f in res.findings))


def t18_the_identifier_scan_covers_the_plugin():
    """T-18 (NFR-6): the plugin package and the marketplace catalog ship to users, so
    the scan must read them (an exclude such as ".claude-plugin/" would hide them)."""
    scanned = set(_public_selection().files)
    for rel in ("claude-plugin/.claude-plugin/plugin.json", "claude-plugin/hooks/hooks.json",
                "claude-plugin/scripts/igorlm_hook.py", "claude-plugin/README.md",
                "claude-plugin/LICENSE",
                ".claude-plugin/marketplace.json"):
        assert rel in scanned, f"the identifier scan skips {rel}"


def entry_points_run_as_scripts():
    """Every igorlm/ entry point must resolve the `igorlm` package when run as a
    SCRIPT (`python3 igorlm/foo.py`), not just when imported as a module — this
    class of defect broke every real runtime path (igorlmctl, the systemd unit)
    invisibly to every import-based test in this suite, because when a file
    under igorlm/ is executed directly, sys.path[0] is igorlm/, not the repo
    root, so `from igorlm import ...` fails with ModuleNotFoundError unless the
    file inserts the repo root onto sys.path itself (see balancer.py's shim).

    This does not require an entry point to fully succeed — mcp (server.py) or a
    backends.toml (all of them) may be legitimately absent — it checks
    only that the `igorlm` package itself resolves."""
    py = sys.executable or "python3"

    def _text(x):
        # subprocess.TimeoutExpired carries whatever partial output the OS pipe
        # buffer had at kill time as raw bytes, even with text=True (a documented
        # CPython quirk — text decoding only applies to a communicate() that
        # returns normally) — so this must tolerate bytes here even though the
        # non-timeout path below never sees them.
        if x is None:
            return ""
        return x if isinstance(x, str) else x.decode(errors="replace")

    cases = [("balancer.py", ["--help"], None), ("server.py", ["--help"], None),
             ("routing_mode.py", ["list"], None)]
    for name, args, env in cases:
        path = os.path.join(ROOT, "igorlm", name)
        try:
            r = subprocess.run([py, path, *args], capture_output=True, text=True,
                               timeout=10, cwd=ROOT, env=env)
            out = _text(r.stdout) + _text(r.stderr)
        except subprocess.TimeoutExpired as e:
            # Belt-and-suspenders: if some environment makes an entry point block,
            # that is not the defect this test checks for, so treat a
            # timeout as tolerated and inspect whatever output was captured
            # before the kill.
            out = _text(e.stdout) + _text(e.stderr)
        assert "No module named 'igorlm'" not in out, f"{name}: {out[:300]}"


# feature_igorlm_share_boost NFR-1: the gate-side modules run on the system python3 of any
# host (3.11 or 3.12 among them), so they parse as 3.11 and import only the stdlib and their
# own package.
STDLIB_GATE_SIDE = ("igorlm/gate_journal.py", "igorlm/view_policy.py",
                    "igorlm/gate_kinds.py", "igorlm/locate.py", "igorlm/briefing_log.py",
                    "igorlm/gates/read_gate.py", "igorlm/gates/bash_gate.py",
                    # the shell gate for Claude Code's PowerShell tool, and its parser
                    "igorlm/gates/powershell_gate.py", "igorlm/gates/pwsh_grammar.py",
                    # feature_claude_code_plugin: the plugin entry and the wiring-mode owner it
                    # imports run on the system python3 too (Phase 2 acceptance)
                    "igorlm/gates/plugin_entry.py", "igorlm/integration.py",
                    # the edits to Claude Code's files that integration.py imports, and that
                    # lib/hooks.sh and lib/doctrine.sh run on the system python3
                    "igorlm/claude_config.py", "igorlm/gates/launch.py",
                    "igorlm/gates/client.py",
                    "igorlm/setting.py", "igorlm/statefile.py", "igorlm/clew_state.py",
                    "igorlm/routing_mode.py", "igorlm/backends.py",
                    "igorlm/gates/clew_gate.py", "igorlm/gates/subagent_brief.py",
                    # the control command (bin/igorlmctl, bin/igorlmctl.cmd): status, version,
                    # help and uninstall must work on the system Python where the venv is
                    # missing or broken, so it and what it imports are stdlib only
                    "igorlm/ctl.py", "igorlm/ctl_link.py", "igorlm/checkout.py",
                    "igorlm/desktop_rule.py", "igorlm/update_result.py",
                    "igorlm/service_control.py", "igorlm/hostos/launchers.py",
                    "igorlm/hostos/_shortcut.py", "igorlm/hostos/desktop.py",
                    "igorlm/hostos/terminal.py",
                    "igorlm/release/layout.py", "igorlm/release/tree.py",
                    # the installer runs on the system Python before any venv exists
                    "igorlm/installer.py", "igorlm/legacy_tray.py",
                    "igorlm/hostos/install.py")


def _imported_roots(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module.split(".")[0]


def gate_side_modules_parse_as_3_11_and_import_only_the_stdlib():
    """T-A7 (NFR-1, NFR-5)."""
    for rel in STDLIB_GATE_SIDE:
        with open(os.path.join(ROOT, rel)) as f:
            tree = ast.parse(f.read(), rel, feature_version=(3, 11))
        foreign = sorted({m for m in _imported_roots(tree)
                          if m != "igorlm" and m not in sys.stdlib_module_names})
        assert not foreign, f"{rel} imports non-stdlib modules: {foreign}"


# feature_open_source_release NFR-1: the release tools that judge the public export run on any
# python3 with git, so they import only the stdlib and the project's own packages.
STDLIB_RELEASE_TOOLS = ("tools/release/scrub.py", "tools/release/archive.py",
                        "igorlm/release/github.py", "tools/release/export_public.py")


def t42_release_tools_import_only_the_stdlib():
    """T-42 (NFR-1)."""
    for rel in STDLIB_RELEASE_TOOLS:
        with open(os.path.join(ROOT, rel)) as f:
            tree = ast.parse(f.read(), rel, feature_version=(3, 11))
        foreign = sorted({m for m in _imported_roots(tree)
                          if m not in ("igorlm", "tools") and m not in sys.stdlib_module_names})
        assert not foreign, f"{rel} imports non-stdlib modules: {foreign}"


# ---- the public tree is self-consistent (feature_open_source_release Phase 4) ----------------
# Private paths whose names a public file may still carry: the release tool's private files
# (tests build scratch repositories that hold files of the same names; the private checkout is
# recognised by them) and the orchestration tree. Every other excluded path is private for real.
NAMED_PRIVATE_PREFIXES = (".claude/", "tools/release/")
# This file names the private paths it guards (TODO.md, the pilot config), on purpose.
GUARD_FILE = "tests/test_repo_layout.py"


def _module_names(rel):
    """The names a test can import `rel` (a .py path) by: its dotted path, and for a file under
    tests/ the same name relative to tests/ (the suites put tests/ on sys.path)."""
    mod = rel[:-3].replace("/", ".")
    mod = mod[:-len(".__init__")] if mod.endswith(".__init__") else mod
    return {mod, mod[len("tests."):]} if mod.startswith("tests.") else {mod}


def _private_top(path, public_dirs):
    """The outermost private part of `path`: its first directory no public file is under, or
    the path itself when every directory above it holds public files."""
    parts = path.split("/")
    for i in range(1, len(parts)):
        prefix = "/".join(parts[:i])
        if prefix not in public_dirs:
            return prefix
    return path


class _PrivateNames:
    """What a public file must not name: the basenames, directory names and module names that
    only private (excluded) paths have."""

    def __init__(self, sel):
        private = [p for p in sel.excluded if not p.startswith(NAMED_PRIVATE_PREFIXES)]
        public_base = {p.rsplit("/", 1)[-1] for p in sel.files}
        public_dirs = {p.rsplit("/", i)[0] for p in sel.files for i in range(1, p.count("/") + 1)}
        tops = {_private_top(p, public_dirs) for p in private}
        # A private package's modules are reached by import (checked below), so their common
        # basenames (update.py, settings.py) are not searched for as text.
        self.basenames = {p.rsplit("/", 1)[-1] for p in private
                          if not (p.endswith(".py") and _private_top(p, public_dirs) != p)}
        self.basenames -= public_base
        self.dirs = {t.rsplit("/", 1)[-1] for t in tops if t.startswith("tests/")} - {
            d.rsplit("/", 1)[-1] for d in public_dirs}
        self.dirs -= {t.rsplit("/", 1)[-1] for t in tops if "/" not in t or t in private}
        public_mods = {m for p in sel.files if p.endswith(".py") for m in _module_names(p)}
        self.modules = {m for p in private if p.endswith(".py")
                        for m in _module_names(p)} - public_mods

    def module_hit(self, name):
        return next((m for m in self.modules if name == m or name.startswith(m + ".")), None)


def _imported_names(tree):
    """Every module name an AST imports, `from pkg import mod` also as `pkg.mod`."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module
            yield from (f"{node.module}.{a.name}" for a in node.names)


def _python_references(rel, text, names):
    """Imports of a private module, and string constants that are a private module or
    directory name (an importlib call, a path built with os.path.join)."""
    try:
        tree = ast.parse(text, rel)
    except SyntaxError as e:
        return [f"{rel}: does not parse ({e.msg})"]
    found = [f"{rel}: imports {name}" for name in _imported_names(tree) if names.module_hit(name)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and (
                node.value in names.dirs or node.value in names.modules):
            found.append(f"{rel}:{node.lineno}: names {node.value!r}")
    return found


def private_references(sel, read):
    """Public files under tests/ (and run-tests.sh) that name a private file: by its basename
    anywhere in the text, or, in Python, by an import or a module or directory name. `read`
    maps a repo-relative path to its bytes. The answer is a sorted list of findings."""
    names = _PrivateNames(sel)
    found = []
    for rel in sel.files:
        if not (rel.startswith("tests/") or rel == "run-tests.sh") or rel == GUARD_FILE:
            continue
        data = read(rel)
        if scrub.is_binary(data):
            continue
        text = data.decode("utf-8")
        found += [f"{rel}: names {b}" for b in sorted(names.basenames)
                  if re.search(rf"(?<![\w.-]){re.escape(b)}(?!\w)", text)]
        found += [f"{rel}: names {d}/" for d in sorted(names.dirs)       # a path through it
                  if re.search(rf"(?<![\w.-]){re.escape(d)}/", text)]
        if rel.endswith(".py"):
            found += _python_references(rel, text, names)
    return sorted(set(found))


def _read_worktree(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return f.read()


def public_tests_name_no_private_file():
    """User decision 2026-11-24: the export is self-consistent. No public test imports, reads
    or names a file the export leaves out (public.txt), so the public suite runs on the public
    tree alone."""
    found = private_references(_public_selection(), _read_worktree)
    assert not found, "public files that name private ones:\n" + "\n".join(found)


def the_reference_check_sees_imports_paths_and_names():
    """The self-consistency check catches each way a test can reach a private file, and lets
    a public test name a public file."""
    sel = archive.PublicSelection(
        files=["tests/test_ok.py", "tests/test_a.py", "tests/test_b.py", "tests/test_c.py",
               "tests/fixtures/shared.json", "tests/run.sh", "tests/test_d.py", "tests/run2.sh"],
        excluded=["tests/secret_harness.py", "tests/vault/__init__.py", "tests/vault/x.py",
                  "tests/fixtures/vault_rec/rec.log", "tests/fixtures/rec_only.json",
                  "tests/fixtures/vault_rec/shared.json",
                  ".claude/notes.md", "tools/release/release.pilot.json"])
    files = {
        "tests/test_ok.py": b"import json\nP = 'fixtures/shared.json'\nQ = 'notes.md'\n"
                            b"R = 'release.pilot.json'\n",
        "tests/test_a.py": b"import secret_harness\nfrom tests.vault import x\n",
        "tests/test_b.py": b"import os\nP = os.path.join('fixtures', 'vault_rec', 'r')\n",
        "tests/test_c.py": b"'''Reads rec_only.json.'''\n",
        "tests/fixtures/shared.json": b"{}\n",
        "tests/run.sh": b"python3 -m tests.vault.x\ncat fixtures/rec_only.json\n",
        "tests/test_d.py": b"P = 'fixtures/vault_rec/shared.json'\nQ = 'tests/vault/x.py'\n",
        "tests/run2.sh": b"cat tests/fixtures/vault_rec/shared.json\npython3 tests/vault/x.py\n",
    }
    found = private_references(sel, files.__getitem__)
    text = "\n".join(found)
    assert not any(f.startswith("tests/test_ok.py") for f in found), text
    assert "tests/test_a.py: imports secret_harness" in found, text
    assert "tests/test_a.py: imports tests.vault" in found, text
    assert "tests/test_b.py:2: names 'vault_rec'" in found, text
    assert "tests/test_c.py: names rec_only.json" in found, text
    assert "tests/run.sh: names rec_only.json" in found, text
    for rel in ("tests/test_d.py", "tests/run2.sh"):               # gate M3: path strings
        assert any(f.startswith(rel) and "vault_rec" in f for f in found), text
        assert any(f.startswith(rel) and "vault" in f.split("names ", 1)[-1]
                   and "vault_rec" not in f for f in found), text


def _says_recorded_on_laptop(rel):
    """A test document that mentions the laptop, or a fixture whose `_source` provenance note
    does (every recording carries one)."""
    text = _read_worktree(rel).decode("utf-8", "replace").lower()
    if rel.endswith(".md"):
        return "laptop" in text
    return rel.startswith("tests/fixtures/") and any(
        "_source" in line and "laptop" in line for line in text.splitlines())


def machine_recordings_stay_private():
    """User decision 2026-11-24: the laptop harness and what was recorded on real machines stay
    in the private repository. No public path under tests/ is named after the laptop, and no
    public test document under tests/ mentions it, nor any public fixture's `_source` note (a
    recording's provenance note names the machine; the public fixtures are synthetic)."""
    sel = _public_selection()
    named = [p for p in sel.files if p.startswith("tests/") and "laptop" in p.lower()]
    assert not named, f"exclude these in {archive.PUBLIC_LIST_PATH}: {named}"
    mention = [p for p in sel.files if p.startswith("tests/") and _says_recorded_on_laptop(p)]
    assert not mention, f"recorded on a real machine (keep private or make synthetic): {mention}"


def _public_repo_url():
    with open(os.path.join(ROOT, "tools", "release", "public.json"), encoding="utf-8") as f:
        return json.load(f)["repo_url"]


def _text(rel):
    return _read_worktree(rel).decode("utf-8")


def t39_the_public_docs_install_from_github_releases():
    """T-39 (FR-14): the README installs from the public repo's releases and clones it over
    https; SECURITY.md and CONTRIBUTING.md exist; docs/RELEASING.md names the export and the
    two publishing commands. The repo URL comes from tools/release/public.json (one site)."""
    url = _public_repo_url()
    readme = _text("README.md")
    assert "Install from a release" in readme, "README has no 'Install from a release' section"
    assert f"{url}/releases" in readme, f"README does not point at {url}/releases"
    assert f"git clone {url}.git" in readme, "README's clone line is not the public https URL"
    for bad in ("ssh://", "git@"):
        assert bad not in readme, f"README still has a {bad} clone line"
    for rel in ("SECURITY.md", "CONTRIBUTING.md"):
        assert os.path.isfile(os.path.join(ROOT, rel)), f"missing {rel}"
    security = _text("SECURITY.md")
    assert f"{url}/security" in security, "SECURITY.md does not say where to report"
    runbook = _text("docs/RELEASING.md")
    for need in ("export_public.py", "check-public", "publish-github"):
        assert need in runbook, f"docs/RELEASING.md does not name {need}"


def t40_the_keys_readme_names_every_trusted_key():
    """T-40 (FR-14): igorlm/release/keys/README.md names the id of every *.pub in that
    directory, and SECURITY.md names them too; the stale 'Empty until' line is gone."""
    keys = os.path.join(ROOT, "igorlm", "release", "keys")
    ids = sorted(n[:-4] for n in os.listdir(keys) if n.endswith(".pub"))
    assert ids, "no trusted key"
    text, security = _text("igorlm/release/keys/README.md"), _text("SECURITY.md")
    for key_id in ids:
        assert key_id in text, f"keys/README.md does not name {key_id}"
        assert key_id in security, f"SECURITY.md does not name {key_id}"
    assert "Empty until" not in text, "keys/README.md still says it is empty"


def readme_setup_section_names_every_check():
    """T-S20 (feature_lmstudio_setup_assistant Task 2.5): the README's setup section names
    every check of the checklist by its title, so the two cannot drift apart."""
    sys.path.insert(0, ROOT)
    from igorlm import setup_check
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    head = "## LM Studio setup checklist"
    assert head in readme, f"README.md has no {head!r} section"
    section = readme.split(head, 1)[1].split("\n## ", 1)[0]
    flat = " ".join(section.split())
    missing = [f"{c.id}: {c.title}" for c in setup_check.CHECKS
               if c.title not in flat or f"| {c.id} |" not in section]
    assert not missing, "the README's setup section does not name: " + "; ".join(missing)
    assert "igorlmctl setup" in section and "setup-summary.json" in section


TESTS = [license_is_mit, t25_the_licence_check_wants_plain_mit,
         t25_an_inserted_clause_is_not_plain_mit, t25_an_altered_grant_is_not_plain_mit,
         t25_reflowed_plain_mit_passes, layout_exists,
         every_path_is_classified_for_the_public_repo, no_machine_specific_identifiers,
         a_public_clone_with_claude_settings_is_not_the_private_checkout,
         t18_the_identifier_scan_covers_the_plugin, entry_points_run_as_scripts,
         gate_side_modules_parse_as_3_11_and_import_only_the_stdlib,
         t42_release_tools_import_only_the_stdlib, readme_setup_section_names_every_check,
         the_reference_check_sees_imports_paths_and_names, public_tests_name_no_private_file,
         machine_recordings_stay_private, t39_the_public_docs_install_from_github_releases,
         t40_the_keys_readme_names_every_trusted_key]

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
