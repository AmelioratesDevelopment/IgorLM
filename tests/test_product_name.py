#!/usr/bin/env python3
"""The product's name at the surfaces a user sees (feature_rename_project T-02..T-09, T-12,
T-24).

A small contract, not a sweep: the package directory, the command-line entry points, the
systemd units and the desktop entry, the Claude Code plugin, the hook table and the doctrine
markers, the test runner's venv variable, the icons and the README's animated banner, the
README opening, the public repository address, and the two English forms a name that ends in
a consonant sound and opens with a vowel sound needs (its possessive and the article before
it). The suites beside this one assert the name everywhere else.

It reads tracked files (listed by git through tools/release/archive.py), runs child
interpreters that import two stdlib-only modules, and runs bash on two sourced libraries
(the bash IgorLM's shell scripts run in on this system: Git for Windows' on Windows; where
there is none, the same facts are still read from the Python the libraries only start, and
the case says that bash was not asked). No service, no home directory, no network.
"""
import base64
import json
import os
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from igorlm import claude_config  # noqa: E402
from igorlm.hostos import files as hostfiles  # noqa: E402
from igorlm.hostos import tools as hosttools  # noqa: E402
from tools.release import archive  # noqa: E402

STEM = "igorlm"                 # package directory, units, CLI, plugin, MCP server
DISPLAY = "IgorLM"              # prose and titles
UPPER = "IGORLM"                # environment prefix and doctrine markers
REPO_ADDRESS = "AmelioratesDevelopment/IgorLM"      # the public repository, owner/repo
PUBLIC_CONFIG = "tools/release/public.json"
CHILD_TIMEOUT = 60
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
RGBA = 6                        # PNG colour type: truecolour with alpha
ICON_SIZES = {f"{STEM}.png": (256, 256), f"{STEM}-128.png": (128, 128),
              f"{STEM}-64.png": (64, 64), f"{STEM}-48.png": (48, 48),
              f"{STEM}-24.png": (24, 24), f"{STEM}-lockup-96.png": (263, 96)}
NOT_SHIPPED_WORDS = ("master", "sheet", "preview", "original")
# The README's animated banner (T-08): one SVG file that GitHub shows as an image, so it must
# carry everything it needs and reach for nothing outside itself.
HERO = f"assets/{STEM}-hero.svg"
HERO_MAX_BYTES = 150_000
HERO_ART = f"assets/{STEM}-128.png"      # the one raster it may embed, byte for byte
SVG = "{http://www.w3.org/2000/svg}"
PNG_DATA_URI = "data:image/png;base64,"
HERO_FORBIDDEN_TAGS = ("script", "foreignObject", "a", "iframe", "audio", "video")
GENERIC_FONTS = ("sans-serif", "monospace")
REDUCED_MOTION = re.compile(r"@media\s*\(\s*prefers-reduced-motion\s*:\s*reduce\s*\)\s*\{[^{}]*"
                            r"\{[^{}]*animation\s*:\s*none")
HERO_LABELS = ("Example", "illustrative, not to scale")
README_OPENING_LINES = 20
README_LOCKUP = f"assets/{STEM}-lockup-96.png"
README_TAGLINE = "Claude does the thinking. Igor does the reading."
README_BENEFIT = "token saver"
README_INDEPENDENCE = "not affiliated with any television show"
IMAGE_SOURCE = re.compile(r'<img\b[^>]*?\bsrc\s*=\s*"([^"]*)"|!\[[^\]]*\]\(\s*([^)\s]+)')
ADDRESS_FILES = ("README.md", "docs/RELEASING.md", "SECURITY.md",      # must each name it
                 "tools/release/release.json", ".github/ISSUE_TEMPLATE/config.yml")
PRIVATE_RECORDS = ".claude/"    # never exported; not read here
# T-24. The patterns are built from the name constants, so this file holds neither form.
OPENING_MARKUP = "[`'\"(\\[*]*"                # a backtick, a quote, a bracket, an asterisk
NAME_FORMS = "(?:" + "|".join(re.escape(n) for n in (DISPLAY, UPPER, STEM)) + ")"
WHOLE_WORD_A = r"(?<![A-Za-z0-9_/.\\-])[Aa]"    # the article, not the end of "n/a" or of a flag
NEXT_LINE = "[ \t]*\n[ \t]*(?:[#*>|/]+[ \t]*)?"   # a line end, then the next line's own opening
POSSESSIVE = re.compile(re.escape(DISPLAY) + "'(?!s)")
ARTICLE = re.compile(WHOLE_WORD_A + "(?: +|" + NEXT_LINE + ")" + OPENING_MARKUP + NAME_FORMS)
# A Python string prefix before an opening quote (f'...', rb'...'): one of f, r, b, u in
# either case, or r with b or f in either order, and not the end of a longer word.
STRING_PREFIX = re.compile(r"(?<![A-Za-z0-9_])(?:[bBfFrRuU]|[bBfF][rR]|[rR][bBfF])\Z")
PREFIX_WINDOW = 3               # the longest prefix and the character before it
POSSESSIVE_NOTE = "the possessive needs its s"
ARTICLE_NOTE = "the article before the name is \"an\""
FINDINGS_SHOWN = 40
# Where an owner/repo of this product is written: after a GitHub host (the site, its API, its
# raw-file host) or after the plugin marketplace command. The repository matches in any case,
# because GitHub resolves every casing to the same repository.
ADDRESS_CONTEXT = (r"(?:api\.github\.com/repos/|raw\.githubusercontent\.com/|github\.com[:/]"
                   r"|marketplace\s+add\s+)")
ADDRESS = re.compile(ADDRESS_CONTEXT + r"([A-Za-z0-9][A-Za-z0-9_.-]*/(?i:" + re.escape(DISPLAY)
                     + r"))(?![A-Za-z0-9_-])")
# A release-tool fixture, not this product's address: an invented owner with the stem as repo.
FIXTURE_ADDRESSES = {"tests/test_release_build.py": {"owner/" + STEM}}


def _path(rel):
    """The absolute path of the checkout-relative `rel` (written with forward slashes)."""
    return os.path.join(ROOT, *rel.split("/"))


def _text(rel):
    """The UTF-8 text of the checkout-relative file `rel`."""
    with open(_path(rel), encoding="utf-8") as f:
        return f.read()


def _json(rel):
    """The JSON document in the checkout-relative file `rel`."""
    return json.loads(_text(rel))


def _child_attribute(module, attribute):
    """`module.attribute` as printed by a child interpreter that has only the checkout root
    added to its path (-I: no environment, no user site; -B: no bytecode written)."""
    code = ("import importlib, sys; sys.path.insert(0, sys.argv[1]); "
            "print(getattr(importlib.import_module(sys.argv[2]), sys.argv[3]))")
    p = subprocess.run([sys.executable, "-I", "-B", "-c", code, ROOT, module, attribute],
                       capture_output=True, text=True, timeout=CHILD_TIMEOUT)
    assert p.returncode == 0, f"cannot import {module}: {p.stderr.strip()[-300:]}"
    return p.stdout.strip()


def _bash_run(*args):
    """bash with `args`, run in the checkout root: the CompletedProcess, or None (said once
    per call) where this system has no bash for IgorLM's shell scripts. The arguments reach
    bash exactly as given (igorlm.hostos.tools.command: Git for Windows' bash reads a plain
    argument list its own way, and a Windows path would lose its backslashes)."""
    bash = hosttools.bash()
    if bash is None:
        print(f"  (no bash on this host, so bash was not asked: {hosttools.BASH_FIX})")
        return None
    return subprocess.run(hosttools.command([bash, *args]), cwd=ROOT, capture_output=True,
                          text=True, encoding="utf-8", timeout=CHILD_TIMEOUT)


def _bash(script, *args):
    """stdout of a bash script run in the checkout root with `args` as $1..., or None where
    there is no bash (_bash_run)."""
    p = _bash_run("-c", script, "bash", *args)
    if p is None:
        return None
    assert p.returncode == 0, f"bash failed: {p.stderr.strip()[-300:]}"
    return p.stdout


def _git_mode(rel):
    """The file mode git records for the tracked file `rel` ("100755", "100644"): what a
    clone, a release archive and the public export hand to every user, whichever system the
    file was committed on."""
    p = subprocess.run(["git", "-C", ROOT, "ls-files", "-s", "--", rel], capture_output=True,
                       text=True, timeout=CHILD_TIMEOUT)
    assert p.returncode == 0 and p.stdout.strip(), f"git does not track {rel}: {p.stderr}"
    return p.stdout.split()[0]


def _key_value(rel, key):
    """The value of the one `key=value` line in a unit or desktop file."""
    values = [line.split("=", 1)[1].strip() for line in _text(rel).splitlines()
              if line.startswith(key + "=")]
    assert len(values) == 1, f"{rel}: expected one {key}= line, found {len(values)}"
    return values[0]


def t02_the_package_directory_imports_under_the_new_name():
    """T-02 (FR-3): the package directory exists with gates/ and release/, and a child Python
    imports the release manifest module from it and reads the product id."""
    for sub in ("", "gates", "release"):
        rel = "/".join(part for part in (STEM, sub) if part)
        assert os.path.isdir(_path(rel)), f"missing directory: {rel}/"
    assert _child_attribute(f"{STEM}.release.manifest", "PRODUCT") == STEM


def t03_the_entry_points_carry_the_new_name():
    """T-03 (FR-3, FR-6): the CLI and the describe helper exist under the name, each as the
    two launchers one tree ships: the `#!` script Linux starts, recorded executable in git
    (and executable in the work tree where files have that bit), and the .cmd Windows starts
    beside it. The CLI's script still parses as bash."""
    for rel in (f"bin/{STEM}ctl", f"bin/{STEM}-describe"):
        assert os.path.isfile(_path(rel)), f"missing: {rel}"
        assert os.path.isfile(_path(rel + ".cmd")), f"missing: {rel}.cmd"
        assert _git_mode(rel) == "100755", f"not executable in git: {rel} ({_git_mode(rel)})"
        if hostfiles.MODES_ENFORCED:
            assert os.access(_path(rel), os.X_OK), f"not executable: {rel}"
    p = _bash_run("-n", _path(f"bin/{STEM}ctl"))
    if p is not None:
        assert p.returncode == 0, f"bin/{STEM}ctl does not parse: {p.stderr.strip()[-300:]}"


def t04_the_units_and_the_desktop_entry_carry_the_new_name():
    """T-04 (FR-6): the four unit files and the desktop template exist under the new names;
    the daemon orders after the balancer unit; the launcher shows the display name, runs the
    CLI's `open` and points at the application icon."""
    units = [f"systemd/{STEM}.service", f"systemd/{STEM}-balancer.service",
             f"systemd/{STEM}-report.service", f"systemd/{STEM}-report.timer"]
    desktop = f"assets/{STEM}.desktop.in"
    for rel in (*units, desktop):
        assert os.path.isfile(_path(rel)), f"missing: {rel}"
    assert f"{STEM}-balancer.service" in _key_value(units[0], "After").split()
    assert _key_value(desktop, "Name") == DISPLAY
    assert _key_value(desktop, "Exec").endswith(f"bin/{STEM}ctl open")
    assert _key_value(desktop, "Icon").endswith(f"assets/{STEM}.png")


def t05_the_plugin_and_the_marketplace_carry_the_new_name():
    """T-05 (FR-6): the plugin manifest and the marketplace catalog both name the plugin by
    the stem, and every script the plugin's hooks run exists in the plugin."""
    plugin = _json("claude-plugin/.claude-plugin/plugin.json")["name"]
    assert plugin == STEM, f"the plugin manifest names the plugin {plugin!r}"
    market = _json(".claude-plugin/marketplace.json")
    assert market["name"] == STEM, f"the marketplace is named {market['name']!r}"
    listed = [p["name"] for p in market["plugins"]]
    assert listed == [STEM], f"the marketplace lists the plugins {listed}"
    # hooks.json quotes the path inside a JSON string (...igorlm_hook.py\" <hook>), so the
    # name ends at a backslash too.
    scripts = set(re.findall(r"\$\{CLAUDE_PLUGIN_ROOT\}/([^\"\s\\]+)",
                             _text("claude-plugin/hooks/hooks.json")))
    assert scripts == {f"scripts/{STEM}_hook.py"}, scripts
    for rel in scripts:
        assert os.path.isfile(_path(f"claude-plugin/{rel}")), f"hooks.json runs a missing {rel}"


def t06_the_hooks_the_doctrine_and_the_tool_prefix_carry_the_new_name():
    """T-06 (FR-6): the hook table's five hooks each start a script under
    <root>/<package>/gates/ (the script is the last word of what is registered: the whole of
    it on Linux, the argument of `python` on Windows); the doctrine markers start with the
    upper-case name; bash, through the two sourced libraries, says the same table and the same
    markers; the transcript tool prefix and the doctrine source name the MCP server by the
    stem."""
    root = os.path.join(os.path.abspath(os.sep), "opt", "checkout")   # /opt/checkout; C:\opt\...
    rows = claude_config.hook_table(root)
    assert len(rows) == 5, rows
    for row in rows:
        assert row.argv[-1].startswith(os.path.join(root, STEM, "gates") + os.sep), row.argv
    assert claude_config.BEGIN_MARK.startswith(f"<!-- {UPPER}:BEGIN"), claude_config.BEGIN_MARK
    assert claude_config.END_MARK.startswith(f"<!-- {UPPER}:END"), claude_config.END_MARK
    table = _bash('source lib/hooks.sh && hooks_table "$1"', root)
    if table is not None:
        commands = [line.split("|")[2] for line in table.splitlines()]
        assert commands == [claude_config.command_text(row.argv) for row in rows], table
    marks = _bash('source lib/doctrine.sh && printf "%s\\n%s\\n" "$BEGIN_MARK" "$END_MARK"')
    if marks is not None:
        assert marks.splitlines() == [claude_config.BEGIN_MARK, claude_config.END_MARK], marks
    prefix = f"mcp__{STEM}__"
    assert _child_attribute(f"{STEM}.eff_events", "MS_PREFIX") == prefix
    named = set(re.findall(r"mcp__([A-Za-z0-9]+)__[a-z_]+", _text("docs/claude-instructions.md")))
    assert named == {STEM}, f"the doctrine source names the MCP servers {sorted(named)}"


def t07_the_test_runner_reads_the_new_venv_variable():
    """T-07 (FR-6): run_all.py takes the venv directory from the new variable name."""
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    try:
        import run_all
    finally:
        sys.path.remove(os.path.join(ROOT, "tests"))
    assert run_all.VENV_ENV == f"{UPPER}_VENV", run_all.VENV_ENV


def _png_header(rel):
    """(width, height, colour type) from a PNG file's IHDR chunk."""
    with open(_path(rel), "rb") as f:
        head = f.read(26)
    assert head[:8] == PNG_SIGNATURE and head[12:16] == b"IHDR", f"{rel} is not a PNG"
    width, height, _depth, colour = struct.unpack(">IIBB", head[16:26])
    return width, height, colour


def t08_the_icons_are_the_approved_set():
    """T-08 (FR-10): each shipped icon is an RGBA PNG of its expected size, the wordmark is a
    PNG, and assets/ holds no photograph and no working file (a master, a sheet, a preview,
    an original)."""
    for name, size in ICON_SIZES.items():
        rel = f"assets/{name}"
        assert os.path.isfile(_path(rel)), f"missing: {rel}"
        width, height, colour = _png_header(rel)
        assert (width, height) == size, f"{rel} is {width} x {height}, expected {size}"
        assert colour == RGBA, f"{rel} has colour type {colour}, expected {RGBA} (RGBA)"
    _png_header(f"assets/{STEM}-wordmark.png")
    for name in sorted(os.listdir(_path("assets"))):
        lowered = name.lower()
        assert not lowered.endswith((".jpg", ".jpeg")), f"assets/{name} is a photograph"
        assert not any(word in lowered for word in NOT_SHIPPED_WORDS), \
            f"assets/{name} is a working file, not a shipped icon"


def _local(name):
    """An XML tag or attribute name without its namespace."""
    return name.rsplit("}", 1)[-1]


def _outside_references(root, css):
    """Every place the SVG `root` (its style sheets joined in `css`) reaches outside its own
    file: a link that is neither an internal `#id` nor an embedded PNG, a `url(` that is not
    `url(#id)`, an address with a scheme, an import, a font file, an event handler."""
    found = []
    for element in root.iter():
        tag = _local(element.tag)
        for name, value in element.attrib.items():
            name, value = _local(name), value.strip()
            embedded = tag == "image" and value.startswith(PNG_DATA_URI)
            if name == "href" and not (value.startswith("#") or embedded):
                found.append(f"<{tag}> links to {value[:40]!r}")
            if name.lower().startswith("on"):
                found.append(f"<{tag}> has the event handler {name}")
            if not embedded and "://" in value:
                found.append(f"<{tag}> {name} holds an address: {value[:40]!r}")
            found += [f"<{tag}> {name} uses url({target[:30]}"
                      for target in re.findall(r"url\(\s*['\"]?([^)]*)", value)
                      if not target.startswith("#")]
        if tag != "style" and "://" in (element.text or "") + (element.tail or ""):
            found.append(f"<{tag}> text holds an address")
    found += [f"the style sheet uses url({target[:30]}"
              for target in re.findall(r"url\(\s*['\"]?([^)]*)", css) if not target.startswith("#")]
    found += [f"the style sheet holds {word}" for word in ("@import", "@font-face", "://")
              if word in css]
    return found


def t08_the_banner_is_one_self_contained_animated_svg():
    """T-08 (FR-10): the README's banner is well-formed SVG under the size cap that scales (a
    viewBox, no fixed size), has a title and a description, moves (keyframes) and stops for a
    reader who asked for reduced motion, and needs nothing outside its own file: no script,
    no link, no external image, font or style sheet. The one raster it embeds is the approved
    128 px icon, byte for byte. It says that it is an example and that its bars are not to
    scale, and the README shows it by a path that exists."""
    assert os.path.isfile(_path(HERO)), f"missing: {HERO}"
    size = os.path.getsize(_path(HERO))
    assert size <= HERO_MAX_BYTES, f"{HERO} is {size:,} bytes, over the {HERO_MAX_BYTES:,} cap"
    text = _text(HERO)
    assert "<!DOCTYPE" not in text and "<?xml-stylesheet" not in text, \
        f"{HERO} declares a document type or an external style sheet"
    root = ET.fromstring(text)
    assert root.tag == SVG + "svg", f"{HERO}: the root element is {root.tag}"
    box = root.get("viewBox", "").split()
    assert len(box) == 4 and all(re.fullmatch(r"\d+(\.\d+)?", n) for n in box), \
        f"{HERO} needs a viewBox of four numbers: {box}"
    assert "width" not in root.attrib and "height" not in root.attrib, \
        f"{HERO} has a fixed size, so it cannot scale with the page"
    for name in ("title", "desc"):
        node = root.find(SVG + name)
        assert node is not None and (node.text or "").strip(), f"{HERO} has no <{name}>"
    tags = {_local(element.tag) for element in root.iter()}
    assert not tags & set(HERO_FORBIDDEN_TAGS), \
        f"{HERO} holds {sorted(tags & set(HERO_FORBIDDEN_TAGS))}"
    css = "\n".join(node.text or "" for node in root.iter(SVG + "style"))
    outside = _outside_references(root, css)
    assert not outside, f"{HERO} reaches outside its own file: " + "; ".join(outside[:6])
    families = re.findall(r"font-family\s*:\s*([^;}]+)", css)
    assert families, f"{HERO} names no font, so its text falls to the viewer's serif default"
    for family in families:
        assert family.split(",")[-1].strip() in GENERIC_FONTS, \
            f"{HERO}: the font list {family.strip()!r} does not end in a generic family"
    assert "@keyframes" in css, f"{HERO} is not animated"
    assert REDUCED_MOTION.search(css), \
        f"{HERO} does not stop its animations under prefers-reduced-motion: reduce"
    images = [element.get("href", "") for element in root.iter(SVG + "image")]
    with open(_path(HERO_ART), "rb") as f:
        art = f.read()
    for source in images:
        assert source.startswith(PNG_DATA_URI), f"{HERO} embeds an image that is not a PNG"
        assert base64.b64decode(source[len(PNG_DATA_URI):], validate=True) == art, \
            f"{HERO} embeds a raster that is not {HERO_ART}"
    shown = " ".join(" ".join(root.itertext()).split())
    for label in HERO_LABELS:
        assert label in shown, f"{HERO} does not say {label!r}"
    sources = [a or b for a, b in IMAGE_SOURCE.findall(_text("README.md"))]
    assert HERO in sources, f"README.md does not show {HERO}"


def t09_the_readme_opens_with_the_brand_the_benefit_and_the_install_path():
    """T-09 (FR-11): the README's opening lines show the lockup (the robot tile with the
    wordmark, named for a reader who cannot see it) before anything else, then the tagline,
    then say "token saver", and carry the non-affiliation line. Every image there is a file
    of this repository under assets/: no badge, no image from another site. An install
    heading comes before the "Why" heading. A phrase may wrap: the opening is compared with
    every run of white space as one space."""
    readme = _text("README.md")
    opening = " ".join("\n".join(readme.splitlines()[:README_OPENING_LINES]).split())
    where = f"in its first {README_OPENING_LINES} lines"
    sources = [a or b for a, b in IMAGE_SOURCE.findall(opening)]
    assert sources and sources[0] == README_LOCKUP, \
        f"README.md's first image {where} is not the lockup {README_LOCKUP}: {sources[:3]}"
    assert re.search(r'<img\b[^>]*\bsrc="' + re.escape(README_LOCKUP) + r'"[^>]*\balt="'
                     + DISPLAY + '"', opening), \
        f"README.md's lockup image has no alt text that says {DISPLAY}"
    for source in sources:
        assert source.startswith("assets/") and os.path.isfile(_path(source)), \
            f"README.md shows {source!r} {where}, which is not a file under assets/"
    marks = [opening.find(README_LOCKUP), opening.find(README_TAGLINE),
             opening.lower().find(README_BENEFIT), opening.find(README_INDEPENDENCE)]
    assert marks[1] >= 0, f"README.md does not carry the tagline {README_TAGLINE!r} {where}"
    assert marks[2] >= 0, f'README.md does not say "{README_BENEFIT}" {where}'
    assert marks[3] >= 0, f"README.md lacks the non-affiliation line {where}"
    assert marks[0] < marks[1] < marks[2], \
        "README.md's opening is not in the order lockup, tagline, benefit"
    headings = [line.lstrip("#").strip().lower() for line in readme.splitlines()
                if re.match(r"#{1,6} ", line)]
    install = [i for i, h in enumerate(headings) if "install" in h]
    why = [i for i, h in enumerate(headings) if re.match(r"why\b", h)]
    assert install and why, f"README.md needs an install heading and a Why heading: {headings[:8]}"
    assert install[0] < why[0], "README.md's first install heading comes after Why"


def _tracked_texts():
    """(path, text) of every tracked or new text file outside the private records."""
    for rel in archive.worktree_paths(ROOT):
        if rel.startswith(PRIVATE_RECORDS):
            continue
        try:
            yield rel, _text(rel)
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue                # a binary file, or a path that is not a readable file


def _addresses_by_file():
    """{path: [owner/repo, ...]} for every tracked or new text file outside the private records
    that names this product as a repository: after a GitHub host or in a marketplace command,
    in any casing of the repository name. The release tool's own fixture is left out."""
    found = {}
    for rel, text in _tracked_texts():
        allowed = FIXTURE_ADDRESSES.get(rel, ())
        hits = [hit for hit in ADDRESS.findall(text) if hit not in allowed]
        if hits:
            found[rel] = hits
    return found


def t12_the_public_repository_address_is_the_same_everywhere():
    """T-12 (FR-12): the release config's repo_url is the one reference; it names the decided
    owner and repository. Every address of this product in any tracked file (github.com, the
    API host, the raw-file host, the bare owner/repo of the marketplace command; any casing
    of the repository) is that same owner/repo, and the five documents and configs that must
    carry it do."""
    repo_url = _json(PUBLIC_CONFIG)["repo_url"]
    assert repo_url.endswith(REPO_ADDRESS), f"{PUBLIC_CONFIG} repo_url is {repo_url}"
    assert ADDRESS.findall(repo_url) == [REPO_ADDRESS], repo_url
    found = _addresses_by_file()
    for rel in ADDRESS_FILES:
        assert rel in found, f"{rel} names no github.com address of {DISPLAY}"
    wrong = {rel: sorted(set(hits)) for rel, hits in found.items()
             if set(hits) != {REPO_ADDRESS}}
    assert not wrong, f"another owner is named for {DISPLAY}: {wrong}"


def _opens_a_quote(before):
    """Whether an apostrophe that follows the text `before` can open a quoted phrase: it does
    not follow a letter or digit, or what it follows is a Python string prefix."""
    return not before[-1:].isalnum() or bool(STRING_PREFIX.search(before))


def _in_open_quote(prefix):
    """Whether `prefix` (a line up to some point) ends inside a single-quoted phrase. An
    apostrophe opens one when it does not follow a letter or digit, or follows a string prefix
    (the f of f'...'), and closes one when no letter or digit follows it, so a contraction
    and a possessive do neither."""
    inside = False
    for i, char in enumerate(prefix):
        if char != "'":
            continue
        if not inside and _opens_a_quote(prefix[max(0, i - PREFIX_WINDOW):i]):
            inside = True
        elif inside and not prefix[i + 1:i + 2].isalnum():
            inside = False
    return inside


def _wording_findings(text):
    """[(line number, note)] for each wrong form in `text`: the display name with an
    apostrophe and no "s" (unless that apostrophe closes a quoted phrase), and the whole word
    "a" before the name in its display, upper-case or stem form, through opening markup, on
    the same line or wrapped onto the next."""
    found = []
    for m in POSSESSIVE.finditer(text):
        line_start = text.rfind("\n", 0, m.start()) + 1
        if not _in_open_quote(text[line_start:m.start()]):
            found.append((text.count("\n", 0, m.start()) + 1, POSSESSIVE_NOTE))
    found += [(text.count("\n", 0, m.start()) + 1, ARTICLE_NOTE) for m in ARTICLE.finditer(text)]
    return sorted(found)


def t24_the_wording_check_sees_each_form_and_nothing_else():
    """T-24's own detection, on text built from the name constants: each form is found in
    each casing, through markup and over a line end; the correct forms, a quoted phrase, a
    slash form, a flag and a longer word are not findings."""
    a, n = "a", DISPLAY
    wrong = {f"{n}' own engine": POSSESSIVE_NOTE, f"ask {n}'": POSSESSIVE_NOTE,
             f"don't ask {n}' daemon": POSSESSIVE_NOTE,
             f"run {a} {n} call": ARTICLE_NOTE, f"{a.upper()} {n} answer": ARTICLE_NOTE,
             f"{a} {UPPER} ERROR": ARTICLE_NOTE, f"{a} {STEM}.service": ARTICLE_NOTE,
             f"{a} `{STEM}` unit": ARTICLE_NOTE, f"{a} '{STEM}_note'": ARTICLE_NOTE,
             f"{a} ({n}) x": ARTICLE_NOTE, f"{a} *{n}*": ARTICLE_NOTE,
             f"{a} [{n}](u)": ARTICLE_NOTE,
             f"needs {a}\n{n} restart": ARTICLE_NOTE, f"# is {a}\n# {n} tool": ARTICLE_NOTE,
             f"is {a} \n    `{STEM}` unit": ARTICLE_NOTE}
    for text, note in wrong.items():
        assert [found for _, found in _wording_findings(text)] == [note], (text, note)
    right = (f"{n}'s own engine", f"{a}n {n} call", f"click 'Update {n}', then", f"the '{n}' tab",
             f"n/{a} ({n} unavailable)", f"-{a} {STEM}", f"met{a} {n}", f"{a} text about {n}",
             f"f'Update {n}'", f"b'{n}'", f"r'{n}'", f"u'{n}'")
    for text in right:
        assert _wording_findings(text) == [], text


def t24_a_prefixed_string_literal_that_ends_in_the_name_is_not_a_possessive():
    """T-24: the apostrophe after a Python string prefix (one of f, r, b, u in either case, or
    a two-letter raw form such as rb, Rb, fr) opens a literal, so a name that closes that
    literal is not a possessive. A longer word before the apostrophe is not a prefix, and a
    literal that is already closed hides nothing after it."""
    n = DISPLAY
    one_letter = [f"{p}'Update {n}'" for p in "fFrRbBuU"]
    two_letter = [f"{p}'{n}'" for p in ("rb", "Rb", "rB", "RB", "br", "Br", "fr", "Fr", "rf",
                                        "rF")]
    in_code = [f"    label = f'Update {n}'", f"print(f'{{count}} calls to {n}')",
               f"names = [b'{n}', r'{n}']", f"x=f'{n}'", f"call(u'{n}', rb'{n}')"]
    for text in one_letter + two_letter + in_code:
        assert _wording_findings(text) == [], text
    still_wrong = (f"def'{n}' own",                 # a word, not a prefix
                   f"bf'{n}' own", f"ub'{n}' own",  # two letters that are no prefix
                   f"x_f'{n}' own", f"2f'{n}' own",   # the letter ends an identifier or a number
                   f"x = f'ok' + {n}' own",         # the literal closed before the name
                   f"x = rb'ok', {n}' daemon")
    for text in still_wrong:
        assert [found for _, found in _wording_findings(text)] == [POSSESSIVE_NOTE], text


def t24_no_text_holds_a_possessive_without_its_s_or_the_wrong_article():
    """T-24 (FR-20): no tracked text file outside the private records holds the display name
    with an apostrophe and no "s", or the word "a" before the name, in any of the three
    casings, on one line or wrapped over two."""
    found = [f"{rel}:{line}: {note}" for rel, text in _tracked_texts()
             for line, note in _wording_findings(text)]
    more = f"\n... and {len(found) - FINDINGS_SHOWN} more" if len(found) > FINDINGS_SHOWN else ""
    assert not found, (f"{len(found)} places need a wording fix:\n"
                       + "\n".join(found[:FINDINGS_SHOWN]) + more)


TESTS = [t02_the_package_directory_imports_under_the_new_name,
         t03_the_entry_points_carry_the_new_name,
         t04_the_units_and_the_desktop_entry_carry_the_new_name,
         t05_the_plugin_and_the_marketplace_carry_the_new_name,
         t06_the_hooks_the_doctrine_and_the_tool_prefix_carry_the_new_name,
         t07_the_test_runner_reads_the_new_venv_variable,
         t08_the_icons_are_the_approved_set,
         t08_the_banner_is_one_self_contained_animated_svg,
         t09_the_readme_opens_with_the_brand_the_benefit_and_the_install_path,
         t12_the_public_repository_address_is_the_same_everywhere,
         t24_the_wording_check_sees_each_form_and_nothing_else,
         t24_a_prefixed_string_literal_that_ends_in_the_name_is_not_a_possessive,
         t24_no_text_holds_a_possessive_without_its_s_or_the_wrong_article]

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
