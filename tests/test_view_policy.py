#!/usr/bin/env python3
"""Tests for igorlm/view_policy.py — the ONE rule for "is this view too big to read raw".

Both view gates (the Read gate's ranged rule and the Bash gate's rule G) call this module,
so their scope, span arithmetic, thresholds and exemptions cannot drift. Pinned
(feature_igorlm_share_boost Phase A):

  T-A4  scope: instruction paths, Claude's temp root, the state dir and images are exempt;
        `.c` / `.py` are source; other text is text,
  T-A5  the span table: Read offset/limit (offset-only, past EOF), `sed -n` single, multi
        and `$`, `head` / `tail` in every form, `cat` / `nl`, the `awk NR` forms, and pipes
        that narrow the span (a pipe into anything else is not a view),
  EC-A1..A4, EC-A10..A13, EC-A19, EC-A20, and the exemption chain of decide() up to the
  health check, which the gates own (kill switch, missing, cap, binary, small, edited,
  cited, granted, insist).

feature_offset_gaps_phase5 (the gate knob; the defaults are unchanged, 120 lines / 6 KB):

  T-01  lines_max() / bytes_max() read <state>/view-lines and view-bytes, then
        IGORLM_VIEW_MAX_LINES / _BYTES, then the defaults; garbage falls back with a note,
  T-02  a 61-line / 3.1 KB span passes at the defaults and is denied at the knob 60 / 3072;
        a 60-line span passes at 60,
  EC-01 a knob of 0, -5, abc or 1e9 is the default with a note, and decide() still decides,
  T-1.2b `python3 -m igorlm.view_policy` (what `igorlmctl gates` runs) shows, sets and
        resets the knob, and refuses a bad value without writing it,
  T-1.4 the docs and the README state the number the code defaults to (drift test).

Real temp files and state dirs; the daemon is never involved. Nothing is mocked.

Run: python3 tests/test_view_policy.py
"""
import contextlib
import io
import os
import re
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import gate_stubs  # noqa: E402  (bash_spelling: a path as Git Bash spells it on Windows)
from igorlm import gate_journal as gj  # noqa: E402
from igorlm import view_policy as vp  # noqa: E402
from igorlm.hostos import shell  # noqa: E402

TOTAL = 1000


def write(path, text, age_s=3600):
    """A real file, its mtime pushed `age_s` into the past (not being edited)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write(text)
    old = time.time() - age_s
    os.utime(path, (old, old))
    return path


def lines(n, width=60):
    return "".join(f"{i:05d} " + "x" * (width - 7) + "\n" for i in range(1, n + 1))


def bash_ranges(cmd, total=TOTAL, cwd="/w"):
    """The file ranges one Bash command views, or None when it is not a view."""
    views = vp.bash_views(cmd, cwd)
    if not views:
        return None
    assert len(views) == 1, views
    return vp.select_ranges(views[0].steps, total)


def read_ranges(offset, limit, total=TOTAL):
    steps = vp.read_steps(offset, limit)
    return None if steps is None else vp.select_ranges(steps, total)


def t_a4_scope_classification():
    """T-A4 (FR-11, D-3, D-4)."""
    with tempfile.TemporaryDirectory() as state:
        tmp = shell.temp_dir()                    # $TMPDIR or /tmp | %TEMP%: the host's answer
        root = os.path.abspath(os.sep + "r")      # the same cases, spelled the system's way
        cases = {"/r/.claude/plans/x.md": vp.EXEMPT, "/r/CLAUDE.md": vp.EXEMPT,
                 "/r/sub/AGENTS.md": vp.EXEMPT, "/r/skills/s/SKILL.md": vp.EXEMPT,
                 os.path.join(root, ".claude", "plans", "x.md"): vp.EXEMPT,
                 os.path.join(root, "sub", "AGENTS.md"): vp.EXEMPT,
                 os.path.join(root, "src", "a.c"): vp.SOURCE,
                 os.path.join(root, "not.claude", "a.c"): vp.SOURCE,
                 os.path.join(tmp, "claude-1000", "x", "y.c"): vp.EXEMPT,
                 os.path.join(tmp, "claude", "s", "1", "y.c"): vp.EXEMPT,    # Windows' root
                 os.path.join(tmp, "claudette", "y.c"): vp.SOURCE,
                 os.path.join(state, "run-abc.txt"): vp.EXEMPT,
                 state + "-other" + os.sep + "a.c": vp.SOURCE,      # a prefix is not the dir
                 "/r/img.PNG": vp.EXEMPT, "/r/doc.pdf": vp.EXEMPT, "/r/n.ipynb": vp.EXEMPT,
                 "/r/src/a.c": vp.SOURCE, "/r/a.py": vp.SOURCE, "/r/inc/a.h": vp.SOURCE,
                 "/r/web/app.tsx": vp.SOURCE, "/r/docs/readme.md": vp.TEXT,
                 "/r/notes.txt": vp.TEXT, "/r/conf.yaml": vp.TEXT}
        for path, want in cases.items():
            got = vp.scope(path, state)
            assert got == want, (path, got, want)
        assert vp.is_source("/r/a.c") and not vp.is_source("/r/a.md")
        # An instruction file is one by its name as this system compares names: any case
        # where case does not tell two files apart (Windows), the exact name elsewhere.
        folds = os.path.normcase("A") == "a"
        assert (vp.scope("/r/claude.md", state) == vp.EXEMPT) == folds
        assert (vp.scope("/r/.CLAUDE/plans/x.md", state) == vp.EXEMPT) == folds


def t_a5_read_spans():
    """T-A5 / EC-A1 / EC-A2 (FR-8): first = max(1, offset); last = first + (limit or 2000)
    - 1, clipped to the file; garbage gives None (allow)."""
    cases = [((None, 200), [(1, 200)]), ((100, None), [(100, 1000)]),
             ((990, 50), [(990, 1000)]), ((1200, 10), []), ((0, 10), [(1, 10)]),
             (("300", "20"), [(300, 319)])]
    for (offset, limit), want in cases:
        got = read_ranges(offset, limit)
        assert got == want, (offset, limit, got, want)
    for offset, limit in (("abc", 10), (1, "x"), (1, 0), (True, 5), (1, [3])):
        assert vp.read_steps(offset, limit) is None, (offset, limit)


def t_a5b_bash_spans():
    """T-A5 / EC-A9..A12 (FR-10): every producer form and the narrowing pipes."""
    cases = {
        "sed -n '100,400p' f.c": [(100, 400)],
        "sed -n 5p f.c": [(5, 5)],
        "sed -n '1,50p;200,400p' f.c": [(1, 50), (200, 400)],
        "sed -n '900,$p' f.c": [(900, 1000)],
        "sed -n '$p' f.c": [(1000, 1000)],
        "head -n 300 f.c": [(1, 300)], "head -300 f.c": [(1, 300)],
        "head -n300 f.c": [(1, 300)], "head --lines=300 f.c": [(1, 300)],
        "head f.c": [(1, 10)],
        "tail -n 300 f.c": [(701, 1000)], "tail -300 f.c": [(701, 1000)],
        "tail -n +100 f.c": [(100, 1000)], "tail f.c": [(991, 1000)],
        "cat f.c": [(1, 1000)], "cat -n f.c": [(1, 1000)], "nl -ba f.c": [(1, 1000)],
        "nl -b a f.c": [(1, 1000)], "sudo cat f.c": [(1, 1000)],
        "awk 'NR>=10 && NR<=400' f.c": [(10, 400)], "awk 'NR==10,NR==400' f.c": [(10, 400)],
        "awk 'NR>=10&&NR<=400{print}' f.c": [(10, 400)],
        "cat f.c | head -50": [(1, 50)],
        "cat -n f.c | sed -n '1,60p'": [(1, 60)],
        "sed -n '100,400p' f.c | head -n 20": [(100, 119)],
        "tail -n 300 f.c | head -5": [(701, 705)],
        "head -n 300 f.c 2>/dev/null": [(1, 300)],
    }
    for cmd, want in cases.items():
        got = bash_ranges(cmd)
        assert got == want, (cmd, got, want)
    not_views = ["sed 's/a/b/' f.c", "sed -n 's/a/b/p' f.c", "head -c 100 f.c",
                 "tail -f f.c", "tail -F f.c", "awk '{print $1}' f.c", "cat f.c | grep x",
                 "cat f.c > out.txt", "cat a.c b.c", "cat $F", "cat <<EOF\nhi\nEOF",
                 "grep -n x f.c", "cat", "cat -", "head -n -5 f.c", "ls -la"]
    for cmd in not_views:
        assert bash_ranges(cmd) is None, (cmd, vp.bash_views(cmd, "/w"))


def t_a5c_bash_paths_resolve_like_the_shell():
    """EC-A13 and T-A38's parse: a quoted path with spaces resolves; `cd` moves the base;
    several commands give several views; a newline separates commands."""
    norm = os.path.normpath                      # a view's path is in the system's spelling
    views = vp.bash_views('cat "my file.c"', "/w")
    assert [v.path for v in views] == [norm("/w/my file.c")], views
    views = vp.bash_views("cd sub && sed -n '1,300p' big.c", "/w")
    assert [v.path for v in views] == [norm("/w/sub/big.c")], views
    views = vp.bash_views("cd /abs\nhead -n 400 x.py; cat ~/y.c", "/w")
    assert [v.path for v in views] == [norm("/abs/x.py"),
                                       norm(os.path.expanduser("~/y.c"))], views
    assert "head -n 400 x.py" in views[0].text, views[0].text


def t_a5c2_every_spelling_of_a_path_the_shell_takes_names_the_file():
    """A Bash command names a file the system's own way, with forward slashes, or (Git Bash
    on Windows) as `/c/dir/f.c`; a `cd` may use any of them too. Each resolves to the real
    file, quoted when it holds a space, and the verdict is the same for all of them. On Linux
    the three spellings are one."""
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        state = os.path.join(d, "state")
        p = write(os.path.join(d, "my src", "big.c"), lines(400))
        spellings = {p, p.replace(os.sep, "/"), gate_stubs.bash_spelling(p)}
        for name in spellings:
            views = vp.bash_views(f"sed -n '1,300p' '{name}'", d)
            assert len(views) == 1 and os.path.samefile(views[0].path, p), (name, views)
            assert vp.decide(views[0].path, views[0].steps, vp.BASH, state=state).deny, name
        for folder in {os.path.dirname(s) for s in spellings}:
            views = vp.bash_views(f"cd '{folder}' && head -n 300 big.c", os.path.dirname(d))
            assert len(views) == 1 and os.path.samefile(views[0].path, p), (folder, views)
        tmp_file = write(os.path.join(shell.temp_dir(), f"igorlm-vp-{os.getpid()}.c"), "x\n")
        try:                                     # the shell's /tmp is the temp directory
            name = "/tmp/" + os.path.basename(tmp_file)
            if os.path.exists(shell.native_path(name)):
                views = vp.bash_views(f"cat {name}", d)
                assert os.path.samefile(views[0].path, tmp_file), views
        finally:
            os.remove(tmp_file)


def t_a5d_measure_counts_lines_and_bytes():
    """EC-A4: CRLF endings and a missing final newline count correctly; bytes are the
    selected lines' own bytes."""
    with tempfile.TemporaryDirectory() as d:
        p = write(os.path.join(d, "crlf.c"), "a\r\nbb\r\nccc")
        span = vp.measure(p, vp.read_steps(1, 10))
        assert (span.lines, span.nbytes, span.first, span.last) == (3, 10, 1, 3), span
        span = vp.measure(p, vp.read_steps(2, 1))
        assert (span.lines, span.nbytes) == (1, 4), span
        p = write(os.path.join(d, "f.c"), lines(300))
        span = vp.measure(p, vp.bash_views("sed -n '1,50p;201,250p' f.c", d)[0].steps)
        assert (span.lines, span.nbytes, span.first, span.last) == (100, 6000, 1, 250), span


def _decide(path, steps, kind="read", state=None, **kw):
    return vp.decide(path, steps, kind, state=state, **kw)


def t_a5e_decide_thresholds_need_both_lines_and_bytes():
    """FR-8 / EC-A3: a candidate only when the span is over 120 lines AND over 6 KB."""
    with tempfile.TemporaryDirectory() as d:
        state = os.path.join(d, "state")
        p = write(os.path.join(d, "src", "big.c"), lines(400))           # 60 B lines
        assert _decide(p, vp.read_steps(1, 121), state=state).deny, "121 lines, 7.2 KB"
        v = _decide(p, vp.read_steps(1, 120), state=state)
        assert (v.deny, v.why) == (False, "small"), v
        short = write(os.path.join(d, "src", "short.c"), lines(400, width=40))
        v = _decide(short, vp.read_steps(1, 150), state=state)
        assert (v.deny, v.why) == (False, "small"), "150 lines of 40 B = 6,000 B"
        wide = write(os.path.join(d, "src", "wide.c"), lines(50, width=800))
        v = _decide(wide, vp.read_steps(1, 50), state=state)
        assert (v.deny, v.why) == (False, "small"), "EC-A3: 50 lines of 40 KB"
        v = _decide(p, vp.read_steps(1, 300), state=state)
        assert (v.deny, v.span.lines, v.span.first, v.span.last) == (True, 300, 1, 300), v


def t_a5f_the_exemption_chain():
    """FR-8 (a)-(e), FR-11: kill switch, scope, missing, cap, binary, edited, cited,
    granted and insist each allow, and the Bash kind is source-only (D-4)."""
    with tempfile.TemporaryDirectory() as d:
        state = os.path.join(d, "state")
        os.makedirs(state)
        p = write(os.path.join(d, "src", "big.c"), lines(400))
        steps, now = vp.read_steps(1, 300), time.time()
        assert _decide(p, steps, state=state).deny
        assert _decide(p, steps, kind="bash", state=state).deny
        doc = write(os.path.join(d, "docs", "big.md"), lines(400))
        assert _decide(doc, steps, state=state).deny, "Read: any text"
        assert _decide(doc, steps, kind="bash", state=state).why == "scope", "Bash: source"
        plan = write(os.path.join(d, ".claude", "plans", "x.md"), lines(600))
        assert _decide(plan, vp.read_steps(1, 500), state=state).why == "scope", "EC-A19"
        raw = write(os.path.join(state, "run-x.txt"), lines(600))
        assert _decide(raw, steps, state=state).why == "scope", "EC-A20"
        assert _decide(os.path.join(d, "nope.c"), steps, state=state).why == "missing"
        huge = write(os.path.join(d, "src", "huge.c"), lines(4000))   # 240 KB
        assert _decide(huge, steps, state=state).why == "cap"
        binary = write(os.path.join(d, "src", "bin.c"), "\x00" + lines(400))
        assert _decide(binary, steps, state=state).why == "binary"
        fresh = write(os.path.join(d, "src", "fresh.c"), lines(400), age_s=19 * 60)
        assert _decide(fresh, steps, state=state).why == "edited", "EC-A21: 19 min"
        aged = write(os.path.join(d, "src", "aged.c"), lines(400), age_s=21 * 60)
        assert _decide(aged, steps, state=state).deny, "EC-A21: 21 min"
        gj.write([gj.record(gj.CITE, p, 10, 290, now=now - 600)], state=state)
        assert _decide(p, steps, state=state).why == "cited"
        assert _decide(p, vp.read_steps(1, 400), state=state).deny, "outside the cite + 20"
        gj.write([gj.record(gj.GRANT, os.path.dirname(doc), now=now - 300)], state=state)
        assert _decide(doc, steps, state=state).why == "granted"
        key = gj.input_key("s1", p, 1, 400)
        gj.write([gj.record(gj.DENY, p, session="s1", key=key, now=now - 30)], state=state)
        assert _decide(p, vp.read_steps(1, 400), state=state, insist_key=key).why == "insist"
        assert _decide(p, vp.read_steps(1, 400), kind="bash", state=state,
                       insist_key=key).deny, "the insist escape is the Read gate's"
        open(os.path.join(state, vp.KILL_SWITCH), "w").close()
        assert _decide(p, vp.read_steps(1, 400), state=state).why == "killed"
        assert vp.killed(state)


# ---- the gate knob (feature_offset_gaps_phase5) ------------------------------------------------
KNOB_ENV = ("IGORLM_VIEW_MAX_LINES", "IGORLM_VIEW_MAX_BYTES")


def _knob(state, lines_=None, nbytes=None):
    """Write the knob's state files (None removes one)."""
    os.makedirs(state, exist_ok=True)
    for name, value in (("view-lines", lines_), ("view-bytes", nbytes)):
        path = os.path.join(state, name)
        if value is None:
            if os.path.exists(path):
                os.remove(path)
            continue
        with open(path, "w") as f:
            f.write(f"{value}\n")


def t_01_the_knob_reads_state_then_env_then_the_default():
    """T-01 (FR-1): the defaults are today's 120 / 6 KB; env beats them; the state file beats
    env; each is read live; the setting names the notes."""
    assert (vp.LINES_MAX, vp.BYTES_MAX) == (120, 6 * 1024), "the defaults ship unchanged"
    with tempfile.TemporaryDirectory() as state:
        assert (vp.lines_max(state, env={}), vp.bytes_max(state, env={})) == (120, 6144)
        env = {"IGORLM_VIEW_MAX_LINES": "80", "IGORLM_VIEW_MAX_BYTES": "4096"}
        assert (vp.lines_max(state, env=env), vp.bytes_max(state, env=env)) == (80, 4096)
        _knob(state, 60, 3072)
        assert (vp.lines_max(state, env=env), vp.bytes_max(state, env=env)) == (60, 3072)
        _knob(state, 90)
        assert (vp.lines_max(state, env=env), vp.bytes_max(state, env=env)) == (90, 4096)
        assert vp.lines_setting(state).read(env=env) == (90, "")
        _knob(state, "junk")
        value, note = vp.lines_setting(state).read(env={})
        assert value == 120 and "junk" in note and "using 120" in note, (value, note)


def _lines_fixture(d, n, width=52):
    return write(os.path.join(d, "src", f"f{n}.c"), lines(n, width=width))


def t_02_a_61_line_3k_span_is_denied_at_the_knob_and_passes_at_the_default():
    """T-02 (FR-1): 61 lines of 52 B (3,172 B) pass at 120 / 6 KB, are denied at 60 / 3072 (the
    byte floor scaled with the line threshold); 60 lines pass at 60."""
    with tempfile.TemporaryDirectory() as d:
        state = os.path.join(d, "state")
        os.makedirs(state)
        p61, p60 = _lines_fixture(d, 61), _lines_fixture(d, 60)
        v = _decide(p61, vp.read_steps(1, 61), state=state)
        assert (v.deny, v.why) == (False, "small"), v
        _knob(state, 60, 3072)
        v = _decide(p61, vp.read_steps(1, 61), state=state)
        assert (v.deny, v.span.lines, v.span.nbytes) == (True, 61, 61 * 52), v
        assert _decide(p61, vp.read_steps(1, 61), kind="bash", state=state).deny
        v = _decide(p60, vp.read_steps(1, 60), state=state)
        assert (v.deny, v.why) == (False, "small"), "60 lines is at the threshold, not over"
        short = write(os.path.join(d, "src", "short.c"), lines(200, width=15))
        v = _decide(short, vp.read_steps(1, 200), state=state)
        assert (v.deny, v.why) == (False, "small"), "200 lines of 15 B = 3,000 B is under 3072"


def ec_01_a_garbage_knob_is_the_default_with_a_note_and_decide_still_decides():
    """EC-01 (NFR-2): 0, -5, abc and 1e9 (in either file) never raise and never change the
    verdict from the defaults'; the note names the offender."""
    with tempfile.TemporaryDirectory() as d:
        state = os.path.join(d, "state")
        p = write(os.path.join(d, "src", "big.c"), lines(400))
        for bad in ("0", "-5", "abc", "1e9"):
            _knob(state, bad, bad)
            assert (vp.lines_max(state, env={}), vp.bytes_max(state, env={})) == (120, 6144), bad
            for setting in (vp.lines_setting(state), vp.bytes_setting(state)):
                value, note = setting.read(env={})
                assert bad in note and "using" in note, (bad, note)
            assert _decide(p, vp.read_steps(1, 121), state=state).deny, bad
            v = _decide(p, vp.read_steps(1, 120), state=state)
            assert (v.deny, v.why) == (False, "small"), (bad, v)
        garbage_env = {"IGORLM_VIEW_MAX_LINES": "many"}
        assert vp.lines_max(os.path.join(d, "none"), env=garbage_env) == 120
        for name in KNOB_ENV:
            os.environ.pop(name, None)


def _cli(*argv, state):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = vp.main(list(argv), state=state)
    return code, out.getvalue(), err.getvalue()


def t_12b_the_gates_cli_shows_sets_and_resets_the_knob():
    """T-1.2b (FR-3, 1.2): `show` names each value and where it came from; `lines N` and
    `bytes N` write the state files; a bad number is refused (exit 2) and writes nothing;
    `lines default` clears one file, `reset` both."""
    with tempfile.TemporaryDirectory() as state:
        code, out, _ = _cli("show", state=state)
        assert code == 0 and "view lines: 120 (default)" in out \
            and "view bytes: 6144 (default)" in out, out
        assert _cli("lines", "60", state=state)[0] == 0
        assert _cli("bytes", "3072", state=state)[0] == 0
        assert vp.lines_max(state, env={}) == 60 and vp.bytes_max(state, env={}) == 3072
        code, out, _ = _cli(state=state)                          # no argument is `show`
        assert "view lines: 60 (state file)" in out and "view bytes: 3072 (state file)" in out
        code, _, err = _cli("lines", "0", state=state)
        assert code == 2 and "0" in err and vp.lines_max(state, env={}) == 60, (code, err)
        assert _cli("lines", "abc", state=state)[0] == 2
        assert _cli("nonsense", state=state)[0] == 2
        assert _cli("lines", "default", state=state)[0] == 0
        assert vp.lines_max(state, env={}) == 120 and vp.bytes_max(state, env={}) == 3072
        assert _cli("reset", state=state)[0] == 0
        assert vp.bytes_max(state, env={}) == 6144
        os.makedirs(state, exist_ok=True)
        with open(os.path.join(state, "view-lines"), "w") as f:
            f.write("junk\n")
        code, out, _ = _cli("show", state=state)
        assert code == 0 and "junk" in out, out                   # the note is shown


def t_14_the_docs_state_the_number_the_code_defaults_to():
    """T-1.4 (drift): the doctrine and the README each say the gate's threshold, and it is
    view_policy's default: change the constant and this fails until the docs follow."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    want_lines, want_kb = f"{vp.LINES_MAX} lines", f"{vp.BYTES_MAX // 1024} KB"
    for rel in ("docs/claude-instructions.md", "README.md"):
        with open(os.path.join(root, rel), encoding="utf-8") as f:
            text = " ".join(f.read().split())
        assert want_lines in text and want_kb in text, (rel, want_lines, want_kb)
        numbers = set(re.findall(r"over (\d+) lines (?:and|AND) (\d+) KB", text))
        assert numbers == {(str(vp.LINES_MAX), str(vp.BYTES_MAX // 1024))}, (rel, numbers)
        assert "IGORLM_VIEW_MAX_LINES" in text, (rel, "the knob must be documented")


def t_a5g_one_program_reader_for_every_shell():
    """producer() and consumer() read the view programs (sed -n, head, tail, cat, nl, awk)
    from an argument vector, whichever shell tokenized it: the Bash parser calls them with
    its own path rule, the PowerShell parser (igorlm/gates/pwsh_grammar.py) with its own, so
    the span arithmetic exists once. The facts a parser may state are the four named here,
    which is all the shell gate's rules judge."""
    cwd = tempfile.gettempdir()
    want = (os.path.normpath(os.path.join(cwd, "f.c")), [(100, 400)])
    assert vp.producer(["sed", "-n", "100,400p", "f.c"], cwd) == want
    seen = []
    other = lambda here, name: seen.append((here, name)) or os.path.join(here, "x", name)  # noqa: E731
    got = vp.producer(["head", "-n", "300", "f.c"], cwd, other)
    assert got == (os.path.normpath(os.path.join(cwd, "x", "f.c")), [(1, 300)]), got
    assert seen == [(cwd, "f.c")], seen
    assert vp.producer(["head", "-n", "300", "f.c"], cwd, lambda here, name: None) is None, \
        "a name the shell's rule cannot place is no view"
    assert vp.producer(["grep", "x", "f.c"], cwd) is None
    assert vp.consumer(["tail", "-n", "5"]) == [("last", 5)] and vp.consumer(["grep", "x"]) is None
    assert vp.bash_views("sed -n '100,400p' f.c", cwd) == [
        vp.View(want[0], [want[1]], "sed -n 100,400p f.c")]
    assert (vp.View._fields, vp.Dump._fields, vp.Sweep._fields, vp.Noisy._fields) == (
        ("path", "steps", "text"), ("path", "text"), ("pattern", "targets", "text"),
        ("kind", "text", "script"))


def client_has_server_reads_claude_codes_own_file_and_errs_towards_registered():
    """igorlm/gates/client.py has_server(port): False only when Claude Code's file can be
    read and holds no server address at this machine's daemon port. A missing or unreadable
    file, the address anywhere in the file, the project's .mcp.json and the declared switch
    all read as registered, so a gate does what it always did unless Claude Code itself says
    the session cannot have the tools."""
    import json
    from igorlm.gates import client
    with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as project:
        env = {"HOME": home, "USERPROFILE": home}
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)                  # `~` is read from the process's own
        try:
            path = os.path.join(home, ".claude.json")
            assert client.has_server(1236, env, project) is True, "no file: unknown"
            os.mkdir(path)
            assert client.has_server(1236, env, project) is True, "unreadable: unknown"
            os.rmdir(path)
            for doc, want in (({"mcpServers": {}}, False),
                              ({"mcpServers": {"igorlm": {"url": "http://127.0.0.1:1236/mcp"}}},
                               True),
                              ({"mcpServers": {"igorlm": {"url": "http://localhost:1236/mcp"}}},
                               True),
                              ({"mcpServers": {"igorlm": {"url": "http://127.0.0.1:1299/mcp"}}},
                               False),
                              ({"projects": {"p": {"mcpServers": {
                                  "igorlm": {"url": "http://127.0.0.1:1236/mcp"}}}}}, True)):
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(doc, f)
                assert client.has_server(1236, env, project) is want, doc
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"mcpServers": {}}, f)
            assert client.has_server(1236, dict(env, IGORLM_GATES_REGISTERED="1"), project)
            with open(os.path.join(project, ".mcp.json"), "w", encoding="utf-8") as f:
                json.dump({"mcpServers": {"igorlm": {"url": "http://127.0.0.1:1236/mcp"}}}, f)
            assert client.has_server(1236, env, project) is True, "the project's own file"
            assert client.has_server(1299, env, project) is False, "another port's server"
            elsewhere = os.path.join(home, "cfg")
            os.mkdir(elsewhere)
            assert client.has_server(1299, dict(env, CLAUDE_CONFIG_DIR=elsewhere), home) \
                is True, "CLAUDE_CONFIG_DIR is where the file is looked for"
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


TESTS = [t_a4_scope_classification, t_a5_read_spans, t_a5b_bash_spans,
         t_a5g_one_program_reader_for_every_shell,
         t_a5c_bash_paths_resolve_like_the_shell,
         t_a5c2_every_spelling_of_a_path_the_shell_takes_names_the_file,
         t_a5d_measure_counts_lines_and_bytes,
         t_a5e_decide_thresholds_need_both_lines_and_bytes, t_a5f_the_exemption_chain,
         t_01_the_knob_reads_state_then_env_then_the_default,
         t_02_a_61_line_3k_span_is_denied_at_the_knob_and_passes_at_the_default,
         ec_01_a_garbage_knob_is_the_default_with_a_note_and_decide_still_decides,
         t_12b_the_gates_cli_shows_sets_and_resets_the_knob,
         t_14_the_docs_state_the_number_the_code_defaults_to,
         client_has_server_reads_claude_codes_own_file_and_errs_towards_registered]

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
