r"""How a path is SPELLED in what Claude Code records, and the one text IgorLM's
effectiveness analyzer keeps for it.

The analyzer (igorlm/eff_events.py, eff_classify.py) reads Claude Code's transcripts: tool
inputs, shell commands, tool output and IgorLM's own answers. Of every path in them it asks
one thing, "is this the file that other call read?", and it answers by comparing text. So
each path is turned, once, into ONE text, and everything after that is plain text rules:

  recorded(path, base=None)   the one text for `path`; a relative path is taken from the
                              directory `base` when one is given. Two spellings this system
                              (and its Bash tool) takes for one file give one text. The text
                              is POSIX-shaped on both systems: `/` between its parts, so
                              "lies under" is `startswith(dir + "/")` and the paths of one
                              directory sort together. `~` is not expanded.
  folded(text)                `text` as the paths and file names inside it compare on this
                              system: what recorded() does to a path, done to running text
                              (an answer, a command line), so a recorded name is found in it
  NAME_FLAGS                  the `re` flags under which a file name matches in text as this
                              system compares names
  shell_word(word, base=None) a word of a shell command with the path it spells in the one
                              separator `/`, when the word is spelled this system's own way;
                              any other word unchanged
  listed_file(line)           the file part of one `file:line:text` line of a search tool's
                              output: what stands before the colon that ends the file name
  PATH_WORD                   regex text: a word of free text that holds a path
  ABS_START                   regex text: how an absolute path starts in text

Linux. One separator, names compared byte for byte, the shell and every tool agree: recorded()
is os.path.normpath of the (joined) path, folded() and shell_word() change nothing, a
`file:line:text` line's file ends at its first colon, a path word holds a `/` and an absolute
path starts with one.

Windows. Claude Code records one file in several spellings: `C:\dir\f.py` (a Read's input, a
PowerShell command), `C:/dir/f.py`, Git Bash's `/c/dir/f.py` (hostos.shell.native_path knows
that one, and `/tmp`), any letter case (the file system ignores it, and the working directory
a transcript row records may start `c:\` where a tool input starts `C:\`). recorded() is the
system's own comparison key (hostos.paths.key: one separator, one case, `.` and `..` folded)
written with `/`: `c:/dir/f.py`. folded() is that for running text: lower case, `/` for every
`\`. In a `file:line:text` line a drive's colon does not end the file name. A path word holds
either separator, and an absolute path starts at a drive too.

A shell word on Windows. A backslash in a word is a path separator or part of a search
pattern (`foo\.bar`, `\d+`), and the text alone does not say which. shell_word() takes it for
a separator when the word starts at a drive (`C:\`), at a share (`\\server\`) or at `.\`,
`..\` or `~\`, and otherwise only when a file or directory by that name exists below `base`
now (the one question this module asks the file system; the analyzer asks the same kind of
question when it tells a directory from a file). A relative backslash path to something that
is gone by the time the transcript is read is therefore left as it is, and the analyzer does
not itemise it.

Stdlib only; nothing is written.
"""
import os
import re

from igorlm.hostos import WINDOWS
from igorlm.hostos import paths
from igorlm.hostos import shell

if WINDOWS:
    NAME_FLAGS = re.IGNORECASE
    PATH_WORD = r"\S*[/\\]\S*"
    ABS_START = r"(?:/|[A-Za-z]:[\\/])"
    _DRIVE_FILE = re.compile(r"[A-Za-z]:[\\/][^:]*")
    _ROOTED_WORD = re.compile(r"[A-Za-z]:[\\/]|\\\\|\.{1,2}\\|~\\")

    def folded(text):
        """`text` in lower case with `/` for every `\\`: as Windows compares the paths and
        the names in it."""
        return os.path.normcase(text).replace("\\", "/")

    def recorded(path, base=None):
        """The one text for `path` (taken from `base` when relative): hostos.paths.key
        written with `/`, after Git Bash's own spelling is read (`/c/dir` is `C:/dir`)."""
        path = shell.native_path(path)
        if base is not None and not paths.absolute(path):
            path = os.path.join(shell.native_path(base), path)
        return folded(os.path.normpath(path))

    def shell_word(word, base=None):
        """`word` with `/` for its backslashes when it spells a path the Windows way (module
        docstring: a rooted word, or a name that exists below `base`); else unchanged."""
        if "\\" not in word:
            return word
        if _ROOTED_WORD.match(word) or (
                base is not None and os.path.exists(os.path.join(shell.native_path(base), word))):
            return word.replace("\\", "/")
        return word

    def listed_file(line):
        """The file part of a `file:line:text` line, with `/` separators: a drive's colon
        belongs to the file name."""
        at_drive = _DRIVE_FILE.match(line)
        head = at_drive.group(0) if at_drive else line.split(":", 1)[0]
        return head.strip().replace("\\", "/")
else:
    NAME_FLAGS = 0
    PATH_WORD = r"\S*/\S*"
    ABS_START = r"/"

    def folded(text):
        """`text` as it is: Linux compares names byte for byte."""
        return text

    def recorded(path, base=None):
        """The one text for `path` (taken from `base` when relative): os.path.normpath."""
        if base is not None and not os.path.isabs(path):
            path = os.path.join(base, path)
        return os.path.normpath(path)

    def shell_word(word, base=None):
        """`word` as it is: the shell's spelling of a path is the system's."""
        return word

    def listed_file(line):
        """The file part of a `file:line:text` line: what stands before its first colon."""
        return line.split(":", 1)[0].strip()
