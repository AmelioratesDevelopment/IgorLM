"""The forbidden-identifier rules of the public export (feature_open_source_release FR-7).

One module owns what must not leave the private repository. Its callers are the export
(tools/release/export_public.py), the zip check (`release.py check-public`) and the repo-layout
test; none of them keeps a pattern of its own.

Two kinds of rule:

* Generic rules, here in code, for shapes that are never right in a public file: a 192.168.x.x
  address (OD-7; 10.x, 172.16/12 and the TEST-NET ranges stay allowed), a home directory
  (`/home/<user>`, `C:\\Users\\<user>`) whose name is not a placeholder, and secret shapes
  (GitHub and GitLab tokens, AWS key ids, a PEM private key, a minisign secret key). A key rule
  needs the key's body after its header, so a document that names the format passes.
* The private denylist (DENYLIST_PATH): the specific private values, one per line, as
  `literal: <text>` (a substring, any case) or `regex: <pattern>` (compiled ignoring case);
  `#` comments and blank lines are skipped. The file exists only in the private repository and
  is never exported: publishing it would publish what it protects.

Findings name the location and the rule id (`denylist:<line>` for a denylist entry), never the
matched text, so a report can be shown without repeating a private value. Text files are
scanned line by line; a binary file (a NUL byte near the start, or not UTF-8) is scanned as
latin-1 so ASCII in image metadata is seen, and its findings carry no line. UTF-16 text inside
a binary is not decoded. Samples that would trip a rule are never written literally in this
module or its tests: they are assembled at run time, so both pass their own scan.

`scan_checkout` scans a working checkout (the repo-layout test and the command line use it).
Run as a script, it scans the current checkout (see `main`) and prints each finding and the
count per rule.
"""
from __future__ import annotations

import argparse
import bisect
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass

if __package__ in (None, ""):                  # run as a script: make the repo importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tools.release import archive  # noqa: E402

DENYLIST_PATH = "tools/release/public-denylist.txt"
# Home-directory names that are placeholders (compared lower-cased). A name written as a
# variable or a template (`$USER`, `${USER}`, `%USERNAME%`, `<user>`) is always a placeholder.
PLACEHOLDER_USERS = frozenset({"user", "username", "you", "me", "u"})
_TEMPLATE_START = ("<", "$", "%")
BINARY_SNIFF = 8192                           # bytes inspected for a NUL to call a file binary
_NAME = r"(?P<name><[^<>\s/\\]*>|%\w+%|\$\{?\w+\}?|[\w.-]+)"
_SEP = r"(?:\\{1,2}|/)"                      # a Windows separator: \, \\ (escaped) or /
_S = r"\\?/"                                 # a POSIX separator, maybe JSON-escaped (\/)
# /home/<name>, /var/home/<name> (Fedora Atomic), /Users/<name> (macOS), /mnt/c/Users/<name> (WSL)
_POSIX_HOME = rf"(?:(?:{_S}var)?{_S}home|(?:{_S}mnt{_S}[a-z])?{_S}Users){_S}"


class DenylistError(ValueError):
    """The denylist cannot be read or has a line that is not a valid entry."""


@dataclass(frozen=True)
class Rule:
    """One forbidden pattern. `rule_id` is what findings show; when `placeholders` is set, a
    match whose `name` group is one of them is allowed."""

    rule_id: str
    pattern: re.Pattern[str]
    placeholders: frozenset[str] = frozenset()

    def offsets(self, text: str) -> Iterator[int]:
        """The start offset of every forbidden match in `text`."""
        for m in self.pattern.finditer(text):
            if m.end() == m.start():
                continue                          # a zero-width match names nothing
            if self.placeholders and _is_placeholder(m.group("name"), self.placeholders):
                continue
            yield m.start()


@dataclass(frozen=True)
class Finding:
    """A rule hit: where (a path or a label), the 1-based line (None for a binary file or a path
    name), the rule id, and the kind of input ("text", "binary" or "path")."""

    where: str
    line: int | None
    rule: str
    kind: str = "text"

    def __str__(self) -> str:
        if self.line is not None:
            return f"{self.where}:{self.line}: {self.rule}"
        return f"{self.where}: {self.kind}: {self.rule}"


def _is_placeholder(name: str, placeholders: frozenset[str]) -> bool:
    """Whether a home-directory `name` is a template or one of `placeholders` (any case)."""
    return name.startswith(_TEMPLATE_START) or name.lower() in placeholders


def _rule(rule_id: str, pattern: str, flags: int = 0, placeholders: frozenset[str] = frozenset()
          ) -> Rule:
    """A Rule from a pattern string (re.error when the pattern does not compile)."""
    return Rule(rule_id, re.compile(pattern, flags), placeholders)


GENERIC_RULES: tuple[Rule, ...] = (
    _rule("lan-address", r"(?<![0-9])192\.168\.[0-9]"),
    _rule("home-path", r"(?<![\w.~-])" + _POSIX_HOME + _NAME, placeholders=PLACEHOLDER_USERS),
    _rule("windows-home-path", r"(?<![\w])[a-z]:" + _SEP + r"+users" + _SEP + _NAME, re.I,
          PLACEHOLDER_USERS),
    _rule("github-token", r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})"),
    _rule("gitlab-token", r"\bglpat-[A-Za-z0-9_-]{20,}"),
    _rule("aws-key-id", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    _rule("pem-private-key",
          r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----[\s\S]{0,300}?(?:\\n|\s)[A-Za-z0-9+/]{40}"),
    _rule("minisign-secret-key",
          r"untrusted comment: minisign (?:encrypted )?secret key[^\n]{0,40}(?:\\n|\s)+"
          r"RW[A-Za-z0-9+/]{40}"),
)


def parse_denylist(data: bytes | str) -> tuple[Rule, ...]:
    """The denylist's entries as rules `denylist:<line>`. DenylistError names the bad line by
    number only, so the error never repeats a private value."""
    if isinstance(data, bytes):
        try:
            data = data.decode("utf-8")
        except UnicodeDecodeError as e:
            raise DenylistError(f"{DENYLIST_PATH} is not UTF-8 "
                                f"({e.reason} at byte {e.start})") from e
    rules = []
    for n, raw in enumerate(data.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        kind, sep, value = line.partition(":")
        kind, value = kind.strip().lower(), value.strip()
        if not sep or kind not in ("literal", "regex") or not value:
            raise DenylistError(f"{DENYLIST_PATH} line {n}: expected 'literal: <text>' or "
                                "'regex: <pattern>'")
        pattern = re.escape(value) if kind == "literal" else value
        try:
            rule = _rule(f"denylist:{n}", pattern, re.I)
        except re.error as e:
            raise DenylistError(f"{DENYLIST_PATH} line {n}: invalid regex ({e.msg})") from e
        if rule.pattern.fullmatch(""):
            raise DenylistError(f"{DENYLIST_PATH} line {n}: the regex matches the empty string")
        rules.append(rule)
    return tuple(rules)


def load_denylist(path: str) -> tuple[Rule, ...]:
    """parse_denylist of the file at `path`; DenylistError when it cannot be read."""
    try:
        with open(path, "rb") as f:
            return parse_denylist(f.read())
    except OSError as e:
        raise DenylistError(f"cannot read the denylist {path}: {e.strerror}") from e


def is_binary(data: bytes) -> bool:
    """A NUL byte near the start, or bytes that are not UTF-8."""
    if b"\0" in data[:BINARY_SNIFF]:
        return True
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


class Rules:
    """The generic rules plus the denylist entries given; every scan returns sorted findings,
    one per rule and line."""

    def __init__(self, denylist: Iterable[Rule] = ()) -> None:
        self.rules: tuple[Rule, ...] = GENERIC_RULES + tuple(denylist)

    def _hits(self, where: str, text: str, kind: str, lines: bool) -> list[Finding]:
        starts = [0] + [m.end() for m in re.finditer("\n", text)] if lines else []
        found = set()
        for rule in self.rules:
            for offset in rule.offsets(text):
                line = bisect.bisect_right(starts, offset) if lines else None
                found.add(Finding(where, line, rule.rule_id, kind))
        return sorted(found, key=lambda f: (f.line or 0, f.rule))

    def scan_text(self, label: str, text: str) -> list[Finding]:
        """Free text (a commit or tag message, an identity), reported as `label:line`."""
        return self._hits(label, text, "text", lines=True)

    def scan_bytes(self, path: str, data: bytes) -> list[Finding]:
        """A file's contents: UTF-8 text by line; anything else, with no line, as latin-1 (ASCII
        metadata) and as UTF-16LE at both byte alignments (Windows EXIF tags, UTF-16 scripts)."""
        if not is_binary(data):
            return self._hits(path, data.decode("utf-8"), "text", lines=True)
        found: set[Finding] = set()
        for text in (data.decode("latin-1"), data.decode("utf-16-le", "ignore"),
                     data[1:].decode("utf-16-le", "ignore")):
            found.update(self._hits(path, text, "binary", lines=False))
        return sorted(found, key=lambda f: f.rule)

    def scan_path(self, path: str) -> list[Finding]:
        """A path name itself."""
        return self._hits(path, path, "path", lines=False)

    def scan_file(self, path: str, data: bytes) -> list[Finding]:
        """The path name and the contents."""
        return self.scan_path(path) + self.scan_bytes(path, data)

    def scan_tree(self, files: Mapping[str, bytes]) -> list[Finding]:
        """scan_file over every (path, bytes), in path order."""
        return [f for path in sorted(files) for f in self.scan_file(path, files[path])]


# ---- a checkout ------------------------------------------------------------------------------
@dataclass
class CheckoutScan:
    """`scan_checkout`'s answer: the findings, the paths public.txt leaves undecided, how many
    files were read, how many denylist entries applied, and which mode ran."""

    findings: list[Finding]
    unclassified: list[str]
    files: int
    denylist: int
    mode: str


def checkout_rules(root: str, denylist: str | None = None) -> tuple[Rules, int, str]:
    """The rules for the checkout at `root`: the generic ones, plus the denylist at `denylist`
    (default `<root>/DENYLIST_PATH` when that file exists). Returns (rules, entries, mode)."""
    path = denylist or os.path.join(root, DENYLIST_PATH)
    if denylist is None and not os.path.isfile(path):
        return Rules(), 0, "generic rules only (no private denylist)"
    deny = load_denylist(path)
    return Rules(deny), len(deny), f"generic rules + {len(deny)} private denylist entries"


def scan_checkout(root: str, every: bool = False, denylist: str | None = None) -> CheckoutScan:
    """Scan the checkout at `root`: what public.txt selects from its tracked and new (not ignored)
    paths, or with `every` all of those paths. Path names and contents are scanned; a symlink is
    a `symlink` finding (the export refuses links); a path deleted in the work tree is skipped.
    DenylistError or archive.ArchiveError when the rules or public.txt cannot be read."""
    rules, entries, mode = checkout_rules(root, denylist)
    paths = archive.worktree_paths(root)
    unclassified: list[str] = []
    if not every:
        with open(os.path.join(root, archive.PUBLIC_LIST_PATH), encoding="utf-8") as f:
            sel = archive.select_public(paths, archive.parse_public_list(f.read()))
        paths, unclassified = sel.files, sel.unclassified
    findings, read = [], 0
    for rel in paths:
        full = os.path.join(root, rel)
        if os.path.islink(full):
            findings.append(Finding(rel, None, "symlink", "path"))
        elif os.path.isfile(full):
            with open(full, "rb") as f:
                findings.extend(rules.scan_file(rel, f.read()))
            read += 1
    return CheckoutScan(findings, unclassified, read, entries, mode)


def main(argv: list[str] | None = None) -> int:
    """Scan a checkout: the public.txt selection (default) or, with --all, every tracked and new
    path. Prints every finding, then the count per rule. Exit 0 when nothing is found and every
    path is classified, 1 on a finding, 2 on an unclassified path or a bad denylist/public.txt."""
    ap = argparse.ArgumentParser(prog="scrub.py", description=main.__doc__)
    ap.add_argument("--root", default=os.getcwd(), help="the checkout to scan (default: cwd)")
    ap.add_argument("--all", action="store_true",
                    help="every tracked and new path, not only the public selection")
    ap.add_argument("--denylist", help=f"denylist file (default: <root>/{DENYLIST_PATH} if any)")
    a = ap.parse_args(argv)
    try:
        res = scan_checkout(a.root, a.all, a.denylist)
    except (DenylistError, archive.ArchiveError, OSError) as e:
        print(f"scrub: {e}", file=sys.stderr)
        return 2
    for f in res.findings:
        print(f)
    counts = Counter(f.rule for f in res.findings)
    scope = "every tracked and new path" if a.all else "the public selection"
    print(f"{res.files} files in {scope}, {res.mode}, {len(res.findings)} findings"
          + "".join(f"\n  {r}: {n}" for r, n in sorted(counts.items())))
    if res.unclassified:
        print(f"unclassified in {archive.PUBLIC_LIST_PATH} (not scanned): "
              + ", ".join(res.unclassified), file=sys.stderr)
        return 2
    return 1 if res.findings else 0


if __name__ == "__main__":
    sys.exit(main())
