#!/usr/bin/env python3
"""Tests for igorlm/hostos/spelling.py: the one text IgorLM's effectiveness analyzer keeps for
a path, and how a path is spelled in what Claude Code records. One contract on Linux and
Windows.

The analyzer answers "did Claude read the file IgorLM just answered about?" by comparing
texts taken from a transcript. On Linux one file has one spelling. On Windows Claude Code
records one file as `C:\\dir\\f.py`, `C:/dir/f.py`, Git Bash's `/c/dir/f.py`, and in any letter
case, so without one text per file every re-read is missed. Every test runs on both systems
against real files and asserts the same thing on both: the judge of "is this the same file"
is the file system itself (os.path.samefile), and for a shell spelling this system's bash.

Pinned:

  * recorded() gives one text for every spelling of a real file that this system, or its
    Bash tool, takes for that file, and a different text for a spelling it takes for another
    path; the text is POSIX-shaped (no backslash, `/` between the parts), stable
    (recorded(recorded(p)) is itself) and still opens the file; `.`, `..` and doubled
    separators are folded and glob characters kept; a relative path is taken from `base`,
    and without a base stays relative; a file below a directory is "under" it as plain text.
  * folded() finds a recorded basename in running text exactly when this system takes the
    two names for one file, and NAME_FLAGS does the same for a regular expression.
  * shell_word() gives a word that spells a path this system's own way the separator `/`,
    and leaves every word that holds no backslash, and a search pattern that holds one,
    exactly as it is.
  * listed_file() is the file part of a real `grep -n` line for a file spelled absolutely,
    relatively and the system's own way; a line that starts with no file gives a text that
    names none.
  * PATH_WORD matches a path of this system in a sentence and ABS_START the start of an
    absolute one, and neither matches plain words.
  * the module is stdlib only and parses as Python 3.11.

Nothing is mocked. The bash is hostos.tools.bash() (Git for Windows' on Windows).

Run: python3 tests/test_hostos_spelling.py
"""
import ast
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import gate_stubs  # noqa: E402  (bash_spelling)
from igorlm.hostos import shell  # noqa: E402
from igorlm.hostos import spelling  # noqa: E402
from igorlm.hostos import tools  # noqa: E402

MODULE = os.path.join(ROOT, "igorlm", "hostos", "spelling.py")


def _tree(d):
    """A real file two directories deep, with capitals and a space in its path, and a second
    file beside it. Returns (directory, file, other file), all real paths."""
    d = os.path.realpath(d)
    path = os.path.join(d, "My Dir", "Sub", "File.c")
    other = os.path.join(d, "My Dir", "Sub", "Other.c")
    os.makedirs(os.path.dirname(path))
    for p, text in ((path, "one file\n"), (other, "another\n")):
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return d, path, other


def _one_file(spelled, real):
    """Whether the file system takes `spelled` for the existing file `real`."""
    return os.path.exists(spelled) and os.path.samefile(spelled, real)


def _spellings(path):
    """{name: spelling} of `path`: the ones a transcript may hold on some system. Which of
    them name the file is this system's answer, asked per spelling by each test."""
    return {"native": path, "forward slashes": path.replace(os.sep, "/"),
            "backslashes": path.replace("/", "\\"), "other case": path.swapcase(),
            "upper": path.upper(), "lower": path.lower(),
            "first letter lowered": path[:1].lower() + path[1:],
            "dotted": os.path.join(os.path.dirname(path), ".", "x", "..") + os.sep * 2
            + os.path.basename(path)}


def t01_every_spelling_of_one_file_is_one_text_and_no_other_path_shares_it():
    with tempfile.TemporaryDirectory() as d:
        d, path, other = _tree(d)
        os.makedirs(os.path.join(os.path.dirname(path), "x"))     # the dotted spelling's `x`
        text = spelling.recorded(path)
        for name, spelled in _spellings(path).items():
            same = spelling.recorded(spelled) == text
            assert same == _one_file(spelled, path), (name, spelled, spelling.recorded(spelled))
        assert spelling.recorded(other) != text and spelling.recorded(path + "x") != text
        assert spelling.recorded(os.path.dirname(path)) != text


def t02_the_bash_tools_spelling_of_a_file_is_the_same_text():
    """What Git Bash also calls the file (`/c/dir/f.c`) is the file bash reads by that name,
    and it has the file's one text; on Linux the shell's spelling is the system's."""
    bash = tools.bash()
    assert bash, tools.BASH_FIX
    with tempfile.TemporaryDirectory() as d:
        d, path, _other = _tree(d)
        spelled = gate_stubs.bash_spelling(path)
        r = subprocess.run(tools.command([bash, "-c", 'cat "$1"', "bash", spelled]),
                           capture_output=True, timeout=60)
        assert (r.returncode, r.stdout) == (0, b"one file\n"), (spelled, r.stderr)
        assert spelling.recorded(spelled) == spelling.recorded(path), spelled
        top = os.path.dirname(os.path.dirname(path))
        for base in (top, gate_stubs.bash_spelling(top)):
            assert spelling.recorded("Sub/File.c", base) == spelling.recorded(path), base
        tmp_name = spelling.recorded("/tmp/igorlm-spelling-absent.txt")
        assert tmp_name == spelling.recorded(
            os.path.join(shell.temp_dir(), "igorlm-spelling-absent.txt")), tmp_name


def t03_the_text_is_posix_shaped_stable_and_still_names_the_file():
    with tempfile.TemporaryDirectory() as d:
        d, path, other = _tree(d)
        text, folder = spelling.recorded(path), spelling.recorded(os.path.dirname(path))
        assert "\\" not in text and text.split("/")[-1] == spelling.folded("File.c"), text
        assert spelling.recorded(text) == text, "recording a recorded text changes nothing"
        assert os.path.samefile(text, path), "the text still opens the file"
        assert os.path.basename(text) == text.rsplit("/", 1)[1]
        assert os.path.isdir(folder) and os.path.isfile(text)
        # "lies under" is a plain text rule, and a sibling whose name only starts alike is out
        assert text.startswith(folder + "/") and spelling.recorded(other).startswith(folder + "/")
        assert not spelling.recorded(os.path.dirname(path) + "x").startswith(folder + "/")
        assert spelling.recorded(d + os.sep) == spelling.recorded(d), "no trailing separator"


def t04_relative_paths_bases_dots_and_globs():
    with tempfile.TemporaryDirectory() as d:
        d, path, _other = _tree(d)
        here = os.path.dirname(path)
        assert spelling.recorded("File.c", here) == spelling.recorded(path)
        assert spelling.recorded("./File.c", here) == spelling.recorded(path)
        assert spelling.recorded("../Sub/File.c", here) == spelling.recorded(path)
        assert spelling.recorded(path, os.path.join(d, "elsewhere")) == spelling.recorded(path), \
            "an absolute path is not moved by a base"
        up = spelling.recorded("..", here)
        assert up == spelling.recorded(os.path.dirname(here)), up
    assert spelling.recorded("a/./b/../c.py") == spelling.recorded("a/c.py") == "a/c.py"
    assert spelling.recorded("a//b.py") == "a/b.py"
    assert spelling.recorded("src/*.c") == "src/*.c", "glob characters are kept"
    assert spelling.recorded("./x/[ab]?.h") == "x/[ab]?.h"
    assert spelling.recorded("~/x.txt") == "~/x.txt", "`~` is the caller's to expand"
    assert spelling.recorded("b.py", "a") == "a/b.py", "a relative base gives a relative text"


def t05_folded_finds_a_recorded_name_where_the_system_takes_the_names_for_one():
    with tempfile.TemporaryDirectory() as d:
        d, path, _other = _tree(d)
        base = os.path.basename(spelling.recorded(path))
        cases = {"as it is": "File.c", "other case": "fILE.C", "upper": "FILE.C"}
        for name, spelled in cases.items():
            one = _one_file(os.path.join(os.path.dirname(path), spelled), path)
            answer = f"It is defined in {spelled}:12 (see the header)."
            assert (base in spelling.folded(answer)) == one, (name, spelling.folded(answer))
            found = re.search(re.escape(base) + r":(\d+)", answer, spelling.NAME_FLAGS)
            assert bool(found) == one, (name, spelling.NAME_FLAGS)
        typed = f"cat {path} | head"                         # a path typed the system's way
        assert spelling.recorded(path) in spelling.folded(typed), spelling.folded(typed)
    assert spelling.folded("") == "" and spelling.folded("plain words") == "plain words"
    once = spelling.folded("Mixed/Case A.py")
    assert spelling.folded(once) == once, "folding a folded text changes nothing"


def t06_a_shell_word_that_spells_a_path_the_systems_way():
    with tempfile.TemporaryDirectory() as d:
        d, path, _other = _tree(d)
        top = os.path.join(d, "My Dir")
        words = ((path, None), (os.path.join("Sub", "File.c"), top),
                 (os.path.join(".", "Sub", "File.c"), top),
                 (os.path.join("..", "My Dir", "Sub"), top))
        for word, base in words:                 # each spelled this system's own way
            got = spelling.shell_word(word, base)
            assert "\\" not in got, (word, got)
            assert spelling.recorded(got, base) == spelling.recorded(word, base), (word, got)
            assert os.path.exists(os.path.join(base or "", got)), got
        # a word without a backslash is never touched, whatever it is
        for word in ("Sub/File.c", "File.c", "-rn", "--include=*.c", "foo_bar", "", "a|b",
                     "http://example.invalid/x", gate_stubs.bash_spelling(path)):
            assert spelling.shell_word(word, top) == word, word
        # a backslash that belongs to a search pattern stays: the word names nothing there
        for pattern in ("foo\\.bar", "\\d+", "a\\|b", "\\bword\\b", "x\\(y\\)", "end\\\\"):
            assert not os.path.exists(os.path.join(top, pattern)), pattern
            assert spelling.shell_word(pattern, top) == pattern, pattern
            assert spelling.shell_word(pattern) == pattern, pattern


def _grep_lines(bash, cwd, name):
    r = subprocess.run(tools.command([bash, "-c", 'grep -n file "$1" /dev/null', "bash", name]),
                       cwd=cwd, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0 and r.stdout.strip(), (name, r.stdout, r.stderr)
    return r.stdout.splitlines()


def t07_the_file_part_of_a_real_search_line():
    bash = tools.bash()
    assert bash, tools.BASH_FIX
    with tempfile.TemporaryDirectory() as d:
        d, path, _other = _tree(d)
        top = os.path.join(d, "My Dir")
        for name in (path, path.replace(os.sep, "/"), "Sub/File.c",
                     gate_stubs.bash_spelling(path)):
            for line in _grep_lines(bash, top, name):
                head = spelling.listed_file(line)
                assert "\\" not in head and ":" not in head[2:], (line, head)
                assert spelling.recorded(head, top) == spelling.recorded(path), (line, head)
        native = f"{path}:12:int x = file;"                   # as a native tool prints it
        assert spelling.recorded(spelling.listed_file(native)) == spelling.recorded(path)
        own = os.path.join("Sub", "File.c") + ":3:  y = 1;"   # this system's relative spelling
        assert spelling.recorded(spelling.listed_file(own), top) == spelling.recorded(path)
    assert spelling.listed_file("12:#include <x.h>") == "12"
    assert spelling.listed_file("no colon here") == "no colon here"
    assert spelling.listed_file("") == ""


def t08_a_path_word_and_the_start_of_an_absolute_path():
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        path = os.path.join(d, "secret_dir", "f.c")           # no space: one word of a sentence
        rel = os.path.join("src", "x.c")
        sentence = f"need exact lines of {path} and {rel} to quote"
        masked = re.sub(spelling.PATH_WORD, "<path>", sentence)
        assert masked == "need exact lines of <path> and <path> to quote", masked
        plain = "need the exact wording of the banner to quote"
        assert re.sub(spelling.PATH_WORD, "<path>", plain) == plain
        for start in (path, "/x/y", path.replace(os.sep, "/")):
            assert re.match(spelling.ABS_START, start), start
        for not_absolute in ("src/x.c", "x.c", "is 12 lines", "~/x", ""):
            assert not re.match(spelling.ABS_START, not_absolute), not_absolute


def t09_stdlib_only_and_python_3_11():
    with open(MODULE, encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source, feature_version=(3, 11))
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
            [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        for name in names:
            top = name.split(".")[0]
            assert top in sys.stdlib_module_names or name.startswith("igorlm.hostos"), name


TESTS = [t01_every_spelling_of_one_file_is_one_text_and_no_other_path_shares_it,
         t02_the_bash_tools_spelling_of_a_file_is_the_same_text,
         t03_the_text_is_posix_shaped_stable_and_still_names_the_file,
         t04_relative_paths_bases_dots_and_globs,
         t05_folded_finds_a_recorded_name_where_the_system_takes_the_names_for_one,
         t06_a_shell_word_that_spells_a_path_the_systems_way,
         t07_the_file_part_of_a_real_search_line,
         t08_a_path_word_and_the_start_of_an_absolute_path,
         t09_stdlib_only_and_python_3_11]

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
