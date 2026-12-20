#!/usr/bin/env python3
"""Tests for the shell gate on Claude Code's PowerShell tool: igorlm/gates/pwsh_grammar.py
(what a PowerShell command line holds) and the gate that judges it (igorlm/gates/
bash_gate.py's rules, started for the PowerShell tool by powershell_gate.py).

WHY. Where Claude Code offers its PowerShell tool (on Windows, by default), shell commands
go through it and a hook that matches `Bash` never fires: `Get-Content big.py`, a
`Get-ChildItem -Recurse | Select-String` sweep or a test run passed ungated. The gate now
reads both shells with ONE policy: a parser per shell produces the same facts
(view_policy.View / Dump / Sweep / Noisy) and one set of rules judges them. Pinned here:

  G-1..G-8   the parser, as pure text (the same on Linux and on Windows, no file opened):
             the syntax it reads, every form it recognises with the exact lines it selects,
             what it deliberately lets through, and that no input makes it raise;
  P-1        PARITY: a PowerShell command and its Bash equivalent get the same denial, of
             the same kind, naming the same IgorLM call with the same arguments;
  P-2        everything the gate allows in Bash it allows in PowerShell (small, not source,
             being edited, cited, granted, bounded, `# direct: <reason>`, IgorLM down, the
             kill switch), and the knob moves both;
  P-3        the `# direct` grammar is the Bash gate's: a reason bypasses, a bare marker gets
             the one-line fix-it;
  P-4        the hook input's tool_name picks the parser, whichever script was started;
  P-5        fail-open: a copy of the script alone, junk on stdin, exit 0 always;
  P-6        the run_and_digest script a PowerShell test run is redirected to is bash (that
             tool runs bash), with the arguments as typed;
  P-7        latency: the PowerShell path costs what the Bash path costs (printed; judged
             against the Bash path's own time in the same run, so a loaded machine, which
             slows both, does not fail it).

The gate is started as Claude Code starts it on the system the suite runs on
(tests/gate_stubs.py hook_argv). The daemon and the balancer are tests/gate_stubs.py's
stand-ins on ephemeral ports (TM-A1, approved: a test never touches the real daemon); every
file is a real file in a throwaway directory, and HOME is a throwaway home.

Run: python3 tests/test_powershell_gate.py
"""
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import gate_stubs  # noqa: E402
from igorlm import gate_journal, gate_kinds  # noqa: E402
from igorlm import view_policy as vp  # noqa: E402
from igorlm.gates import bash_gate, launch  # noqa: E402
from igorlm.gates import pwsh_grammar as ps  # noqa: E402

SCRATCH = os.path.realpath(tempfile.mkdtemp(prefix="igorlm-pwsh-gate-"))
WORK = os.path.join(SCRATCH, "work")             # the grammar cases' working directory
WHOLE = [(1, None)]


def at(*parts):
    """A path under WORK as this system spells it."""
    return os.path.normpath(os.path.join(WORK, *parts))


def facts(cmd, cwd=WORK):
    """The facts of a PowerShell command line, as the gate gets them."""
    return list(bash_gate.powershell_facts(cmd, cwd))


def views(cmd, cwd=WORK):
    return [(f.path, f.steps) for f in facts(cmd, cwd) if isinstance(f, vp.View)]


def others(cmd, cwd=WORK):
    return [f for f in facts(cmd, cwd) if not isinstance(f, vp.View)]


# ---- G: the parser, as pure text ---------------------------------------------------------------
def g1_the_syntax_it_reads():
    """G-1: statements, pipelines and words. Quotes (single: literal, '' is a quote; double:
    "" and backtick escapes), the backtick, comments, the call operator, separators, nesting,
    redirections and comma lists."""
    def shape(cmd):
        return [[[(t.kind, t.text) for t in stage.toks] for stage in line]
                for line in ps.statements(cmd)]
    W, Q, D, O = ps.WORD, ps.QUOTED, ps.DYNAMIC, ps.OTHER
    assert shape("gc a.py | select -First 5; ls") == [
        [[(W, "gc"), (W, "a.py")], [(W, "select"), (W, "-First"), (W, "5")]], [[(W, "ls")]]]
    assert shape("gc 'it''s a.py' \"b \"\"c\"\" `\"d\"") == [
        [[(W, "gc"), (Q, "it's a.py"), (Q, 'b "c" "d')]]]
    dollars = shape('gc "$env:X\\a.py" $f "x$" a`$b x$ "$(gc \'b c\' | x)" ${a b}')[0][0]
    assert [kind for kind, _ in dollars] == [W, D, D, Q, Q, W, D, D], dollars
    assert dollars[3:6] == [(Q, "x$"), (Q, "a$b"), (W, "x$")], "a lone $ is a dollar sign"
    assert shape("a && b || c\nd & e") == [[[(W, "a")]], [[(W, "b")]], [[(W, "c")]],
                                            [[(W, "d")]], [[(W, "e")]]]
    assert shape("a |\n  b") == [[[(W, "a")], [(W, "b")]]], "a pipe carries over the line end"
    assert shape("a `\n  -b") == [[[(W, "a"), (W, "-b")]]], "a backtick continues the line"
    assert shape("a # c | d ; e\nb <# x ; y #> c") == [[[(W, "a")]], [[(W, "b"), (W, "c")]]]
    assert shape("a#b") == [[[(W, "a#b")]]], "a # inside a word is no comment"
    line = ps.statements("& 'C:\\my tools\\pytest.exe' -q")[0]
    assert line[0].call and ps._name(line[0]) == "c:\\my tools\\pytest"
    assert not ps.statements("'pytest' -q")[0][0].call
    assert ps._name(ps.statements("'pytest' -q")[0][0]) is None, "a string is not a command"
    assert ps._name(ps.statements("PyTest.EXE -q")[0][0]) == "pytest"
    assert shape("a { b; c | d } e") == [[[(W, "a"), (O, ""), (W, "e")]]]
    assert shape("(gc a.py)[0..9] | b") == [[[(ps.GROUP, "gc a.py"), (ps.INDEX, "0..9")],
                                             [(W, "b")]]]
    assert shape("(gc a.py).Count")[0][0][0] == (ps.GROUP, "gc a.py")
    assert shape("(gc a.py).Count")[0][0][1][0] == O
    assert shape("a 2>&1 > out.txt 2>$null") == [
        [[(W, "a"), (ps.REDIRECT, "2>&1"), (ps.REDIRECT, ">"), (W, "out.txt"),
          (ps.REDIRECT, "2>"), (D, "")]]]
    assert shape("a 2 >> b")[0][0] == [(W, "a"), (W, "2"), (ps.REDIRECT, ">>"), (W, "b")]
    toks = ps.statements("x -Index 0, 1 ,2 'a,b' c,d")[0][0].toks
    assert [t.items for t in toks[2:]] == [("0", "1", "2"), ("a,b",), ("c", "d")], toks
    assert shape("x @args @{a=1} @(1,2) a@b") == [[[(W, "x"), (D, ""), (D, ""), (D, ""),
                                                    (W, "a@b")]]]
    assert shape("x --% a | b ; c\nd")[0][0][1][0] == O, "--% : the rest of the line is not read"
    assert shape("x --% a | b ; c\nd")[1] == [[(W, "d")]]
    assert shape("x @'\na | b ; '\n'@ y\nz")[1] == [[(W, "z")]], \
        "a here-string is one unknown word"
    assert shape("[IO.File]::ReadAllText('a.py')")[0][0][0][0] == O
    for junk in ("gc 'a.py", 'gc "a.py', "gc (a.py", "gc a.py)", "x { y", "x }", "@'\nopen"):
        try:
            ps.statements(junk)
        except ValueError:
            continue
        raise AssertionError(f"{junk!r}: quotes or brackets that do not balance must not parse")


def g2_views_and_the_lines_they_select():
    """G-2: every view form, with the file and the exact selection steps (the same steps
    view_policy.select_ranges takes from the Bash parser)."""
    big = at("big.py")
    table = [
        ("Get-Content big.py", WHOLE),
        ("gc big.py", WHOLE), ("cat big.py", WHOLE), ("type big.py", WHOLE),
        ("GET-CONTENT BIG.PY", None),            # the name in any case: see below
        ("Get-Content -Path big.py", WHOLE),
        ("Get-Content -LiteralPath big.py", WHOLE),
        ("Get-Content -LP big.py", WHOLE), ("Get-Content -PSPath big.py", WHOLE),
        ("Get-Content .\\big.py", WHOLE), ("Get-Content ./big.py", WHOLE),
        ("Get-Content 'big.py'", WHOLE), ('Get-Content "big.py"', WHOLE),
        ("Get-Content big.py -Raw", WHOLE),
        ("Get-Content big.py -Encoding UTF8 -ReadCount 0 -Force", WHOLE),
        ("Get-Content big.py -ErrorAction SilentlyContinue", WHOLE),
        ("Get-Content big.py -ea 0 -Verbose", WHOLE),
        ("Get-Content big.py 2>&1", WHOLE), ("Get-Content big.py 2>$null", WHOLE),
        ("Get-Content big.py -TotalCount 300", [(1, 300)]),
        ("Get-Content big.py -First 300", [(1, 300)]),
        ("Get-Content big.py -Head 300", [(1, 300)]),
        ("Get-Content big.py -TotalCount:300", [(1, 300)]),
        ("Get-Content big.py -to 300", [(1, 300)]),          # an unambiguous prefix
        ("Get-Content big.py -totalcount 300", [(1, 300)]),
        ("Get-Content -TotalCount 300 -Path big.py", [(1, 300)]),
        ("Get-Content -TotalCount 300 big.py", [(1, 300)]),
        ("Get-Content big.py -TotalCount -1", WHOLE),
        ("Get-Content big.py -Tail 300", [("last", 300)]),
        ("Get-Content big.py -Last 300", [("last", 300)]),
        ("Get-Content big.py -ta 300", [("last", 300)]),
        ("more big.py", WHOLE), ("more.com big.py", WHOLE),
        ("& Get-Content big.py", WHOLE), ("& 'Get-Content' big.py", WHOLE),
        ("sed -n '100,400p' big.py", [(100, 400)]),          # the programs, in PowerShell
        ("sed -n 100,400p big.py", [(100, 400)]),
        ("head -n 300 big.py", [(1, 300)]), ("tail -n 300 big.py", [("last", 300)]),
        ("nl -ba big.py", WHOLE), ("awk 'NR>=10 && NR<=400' big.py", [(10, 400)]),
    ]
    for cmd, first in table:
        if first is None:
            assert views(cmd) == [(at("BIG.PY"), [WHOLE])], cmd
        else:
            assert views(cmd) == [(big, [first])], (cmd, views(cmd))
    narrowed = [
        ("gc big.py | Select-Object -First 300", [WHOLE, [(1, 300)]]),
        ("gc big.py | select -First 300", [WHOLE, [(1, 300)]]),
        ("gc big.py | select -f 300", [WHOLE, [(1, 300)]]),
        ("gc big.py | select -First:300", [WHOLE, [(1, 300)]]),
        ("gc big.py | select -Last 300", [WHOLE, [("last", 300)]]),
        ("gc big.py | select -Skip 99", [WHOLE, [(100, None)]]),
        ("gc big.py | select -Skip 99 -First 301", [WHOLE, [(100, 400)]]),
        ("gc big.py | select -First 301 -Skip 99", [WHOLE, [(100, 400)]]),
        ("gc big.py | select -Index 0,5,9", [WHOLE, [(1, 1), (6, 6), (10, 10)]]),
        ("gc big.py | select -Index 0, 5, 9", [WHOLE, [(1, 1), (6, 6), (10, 10)]]),
        ("gc big.py | select -Index (99..399)", [WHOLE, [(100, 400)]]),
        ("gc big.py -TotalCount 400 | select -Last 301", [[(1, 400)], [("last", 301)]]),
        ("gc big.py -TotalCount 400 | select -Skip 99 | select -First 10",
         [[(1, 400)], [(100, None)], [(1, 10)]]),
        ("gc big.py | head -n 50", [WHOLE, [(1, 50)]]),
        ("gc big.py | tail -n 50", [WHOLE, [("last", 50)]]),
        ("gc big.py | Out-String", [WHOLE, WHOLE]),
        ("gc big.py | Out-Host", [WHOLE, WHOLE]),
        ("gc big.py | select -First 300 | Write-Output", [WHOLE, [(1, 300)], WHOLE]),
        ("(gc big.py)[99..399]", [WHOLE, [(100, 400)]]),
        ("(Get-Content big.py)[0]", [WHOLE, [(1, 1)]]),
        ("(gc big.py)[ 399 .. 99 ]", [WHOLE, [(100, 400)]]),
        ("(gc big.py)[-300..-1]", [WHOLE, [("last", 300)]]),
        ("(gc big.py)[-1]", [WHOLE, [("last", 1)]]),
        ("(gc big.py)[0,5,9]", [WHOLE, [(1, 1), (6, 6), (10, 10)]]),
        ("(gc big.py -TotalCount 400)[-301..-1]", [[(1, 400)], [("last", 301)]]),
        ("(gc big.py | select -First 400)[99..399]", [WHOLE, [(1, 400)], [(100, 400)]]),
        ("(gc big.py)[99..399] | select -First 5", [WHOLE, [(100, 400)], [(1, 5)]]),
        ("(gc big.py)", [WHOLE]),
        ("gc big.py `\n   -TotalCount 300 |\n   select -Last 5", [[(1, 300)], [("last", 5)]]),
    ]
    for cmd, steps in narrowed:
        assert views(cmd) == [(big, steps)], (cmd, views(cmd))
    # The same lines as the Bash parser selects for the equivalent command (one arithmetic).
    for bash, pwsh in (("sed -n '100,400p' big.py", "gc big.py | select -Skip 99 -First 301"),
                       ("head -n 300 big.py", "gc big.py -TotalCount 300"),
                       ("tail -n 300 big.py", "gc big.py -Tail 300"),
                       ("cat big.py | sed -n '100,400p'", "(gc big.py)[99..399]"),
                       ("head -n 400 big.py | tail -n 301",
                        "gc big.py -Head 400 | select -Last 301")):
        a = vp.select_ranges(vp.bash_views(bash, WORK)[0].steps, 600)
        b = vp.select_ranges(views(pwsh)[0][1], 600)
        assert a == b, (bash, a, pwsh, b)
    # Several statements: every view of the line, each from its own directory.
    assert views("gc big.py -TotalCount 5; cd sub; gc big.py") == [
        (big, [[(1, 5)]]), (at("sub", "big.py"), [WHOLE])]


def g3_paths_resolve_like_powershell_would():
    """G-3: both separators, `~`, absolute and relative names; Git Bash's /c/dir spelling is
    not a PowerShell path; and the working directory follows Set-Location, Push-Location and
    Pop-Location."""
    home = os.path.expanduser("~")
    assert views("gc sub\\dir\\big.py") == views("gc sub/dir/big.py") == [
        (at("sub", "dir", "big.py"), [WHOLE])]
    assert views("gc ~\\big.py") == views("gc ~/big.py") == [
        (os.path.join(home, "big.py"), [WHOLE])]
    absolute = at("elsewhere", "big.py")
    assert views(f"gc '{absolute}'", os.path.join(SCRATCH, "other")) == [(absolute, [WHOLE])]
    drive, rest = os.path.splitdrive(absolute)
    if drive:                # where bash spells a drive as /c/..: PowerShell does not
        spelled = "/" + drive[0].lower() + rest.replace("\\", "/")
        assert views(f"gc {spelled}")[0][0] != absolute, "a Git Bash path is not PowerShell's"
    for cd in ("cd sub", "Set-Location sub", "sl sub", "chdir sub", "Set-Location -Path sub",
               "cd -LiteralPath 'sub'", "pushd sub", "Push-Location sub", "CD .\\sub"):
        assert views(cd + "; gc big.py") == [(at("sub", "big.py"), [WHOLE])], cd
    assert views("cd sub; cd ..; gc big.py") == [(at("big.py"), [WHOLE])]
    assert views("pushd sub; gc a.py; popd; gc b.py") == [
        (at("sub", "a.py"), [WHOLE]), (at("b.py"), [WHOLE])]
    assert views("cd sub\ngc big.py") == [(at("sub", "big.py"), [WHOLE])]
    assert views("cd sub && gc big.py") == [(at("sub", "big.py"), [WHOLE])]
    # A directory that cannot be known: relative names are not judged, absolute ones are.
    for lost in ("cd $dir", "cd -", "cd +", "popd", "Set-Location (Get-Item x)",
                 "cd sub -StackName x", "pushd $x", "cd a*"):
        assert views(lost + "; gc big.py") == [], lost
        assert views(f"{lost}; gc '{absolute}'") == [(absolute, [WHOLE])], lost
        assert others(lost + "; Get-ChildItem -Recurse | Select-String foo") == [], lost
        assert others(lost + "; pytest -q") == [], lost


def g4_dumps_sweeps_and_noisy_commands():
    """G-4: the other facts. A Dump is a whole-file Get-Content as a pipeline's first
    command; a Sweep is a recursive listing piped to Select-String, findstr /s, or grep -r /
    rg; a Noisy is the Bash gate's own table asked with the program's arguments."""
    big = at("big.log")
    for cmd in ("Get-Content big.log", "gc big.log -Raw", "type big.log", "more big.log",
                "gc big.log | Select-String ERROR", "gc big.log | Where-Object { $_ }",
                "cat big.log | findstr ERROR"):
        assert others(cmd) == [vp.Dump(big, cmd)], (cmd, others(cmd))
    for cmd in ("gc big.log -TotalCount 50", "gc big.log -Tail 50", "$x = gc big.log",
                "gc big.log > out.txt", "gc big.log | Out-File out.txt -Encoding utf8",
                "gc big.log | Set-Content copy.log", "gc big.log | Out-Null",
                "gc big.log | Select-String ERROR | Add-Content errors.log",
                "gc big.log | Set-Clipboard", "gc big.log | clip",
                "gc a.log, b.log", "gc *.log"):
        assert not [f for f in others(cmd) if isinstance(f, vp.Dump)], cmd
    sweeps = [
        ("Get-ChildItem -Recurse | Select-String foo", "foo", [WORK]),
        ("gci -r | sls foo", "foo", [WORK]),
        ("ls -s | sls foo", "foo", [WORK]),
        ("dir -Recurse | Select-String -Pattern 'foo bar'", "foo bar", [WORK]),
        ("Get-ChildItem src -Recurse | Select-String foo", "foo", [at("src")]),
        ("Get-ChildItem -Path src -Recurse -Filter *.py | Select-String foo", "foo",
         [at("src")]),
        ("Get-ChildItem src, tests -Recurse -Include *.py,*.md -File | sls foo", "foo",
         [at("src"), at("tests")]),
        ("Get-ChildItem src\\*.py -Recurse | sls foo", "foo", [at("src")]),
        ("Get-ChildItem . *.py -Recurse | sls foo", "foo", [at(".")]),
        ("Get-ChildItem -Depth 3 | sls foo", "foo", [WORK]),
        ("gci -r | Select-String 'x$' -CaseSensitive -SimpleMatch -List", "x$", [WORK]),
        ("gci -r | sls -Pattern foo -Context 2 | select -First 30", "foo", [WORK]),
        ("gci -r | ? { $_.Length -lt 1mb } | sls foo", "foo", [WORK]),
        ("gci -r | Where-Object Extension -eq .py | sls foo", "foo", [WORK]),
        ("gci -r | sls foo > hits.txt", "foo", [WORK]),
        ("findstr /s /n foo *.py", "foo", [WORK]),
        ("findstr /sin foo *.py src\\*.c", "foo", [WORK, at("src")]),
        ("findstr /S /I /C:\"foo bar\" *.py", "foo bar", [WORK]),
        ("FINDSTR.EXE /s foo src\\*.c", "foo", [at("src")]),
        ("grep -rn foo src", "foo", [at("src")]),
        ("rg foo", "foo", [WORK]),
        ("rg foo src tests | select -First 20", "foo", [at("src"), at("tests")]),
        ("& rg.exe 'foo bar' src", "foo bar", [at("src")]),
    ]
    for cmd, pattern, targets in sweeps:
        got = others(cmd)
        assert len(got) == 1 and isinstance(got[0], vp.Sweep), (cmd, got)
        assert (got[0].pattern, [os.path.normpath(t) for t in got[0].targets]) == \
            (pattern, [os.path.normpath(t) for t in targets]), (cmd, got)
    for cmd in ("Get-ChildItem | Select-String foo",                  # not recursive
                "Select-String foo *.py", "sls -Path src\\*.py -Pattern foo",
                "Get-ChildItem -Recurse",                              # a listing, no search
                "Get-ChildItem -Recurse -Name | Select-String foo",    # names, not files
                "Get-ChildItem -Recurse -Directory | Select-String foo",
                "Get-ChildItem -Recurse | Select-String foo -Quiet",   # a yes or no
                "Get-ChildItem -Recurse | Select-String foo | Measure-Object",   # a tally
                "gci -r | sls foo | measure",
                "gci -r | sls $pattern", "gci -r $dir | sls foo",
                "gci -r | sls foo -Path x.py",                         # searches x.py instead
                "gci -r | ForEach-Object { sls foo $_ }",
                "gci -r | sort Name | sls foo",
                "findstr foo *.py", "findstr /s foo", "findstr /s /g:pats.txt *.py",
                "gc a.txt | findstr /s foo", "grep -n foo a.py", "grep -rc foo src"):
        assert not [f for f in others(cmd) if isinstance(f, vp.Sweep)], (cmd, others(cmd))
    noisy = [
        ("pytest", gate_kinds.BASH_BUILD, "pytest"),
        ("pytest -q tests\\test_a.py", gate_kinds.BASH_BUILD, "pytest -q 'tests\\test_a.py'"),
        ("python -m pytest tests -q 2>&1", gate_kinds.BASH_BUILD, "python -m pytest tests -q"),
        ("& pytest.exe -k 'a b'", gate_kinds.BASH_BUILD, "pytest.exe -k 'a b'"),
        ("PYTEST -q", gate_kinds.BASH_BUILD, "PYTEST -q"),
        ("make all", gate_kinds.BASH_BUILD, "make all"),
        ("ninja -C build", gate_kinds.BASH_BUILD, "ninja -C build"),
        ("invoke build", gate_kinds.BASH_BUILD, "invoke build"),
        ("idf.py build", gate_kinds.BASH_BUILD, "idf.py build"),
        ("git log", gate_kinds.BASH_GITLOG, "git log"),
        ("git log --stat -- src", gate_kinds.BASH_GITLOG, "git log --stat -- src"),
        ("journalctl -u igorlm", gate_kinds.BASH_JOURNALCTL, "journalctl -u igorlm"),
        # A run sent to a file is still a run (the Bash gate judges `pytest > log` so): the
        # script handed over leaves the redirection out, run_and_digest keeps the output.
        ("pytest -q > out.txt 2>&1", gate_kinds.BASH_BUILD, "pytest -q"),
        ("pytest -q *> out.txt", gate_kinds.BASH_BUILD, "pytest -q"),
    ]
    for cmd, kind, script in noisy:
        assert others(cmd) == [vp.Noisy(kind, cmd, script)], (cmd, others(cmd))
    assert others("cd sub; pytest -q; git log -5") == [
        vp.Noisy(gate_kinds.BASH_BUILD, "pytest -q", "pytest -q")]
    for cmd in ("git log -5", "git log --oneline", "git log -n 20", "git status", "git diff",
                "journalctl -n 50", "python script.py", "python -m pip list", "invoke test",
                "$r = pytest", "pytest $args", "pytest --% -q",
                "Start-Job { pytest }", "if ($x) { pytest }", "'pytest'", "echo pytest",
                "echo x | pytest", ".\\venv\\Scripts\\pytest.exe -q"):
        assert others(cmd) == [], (cmd, others(cmd))


def g5_bounded_is_the_bash_gates_notion():
    """G-5: a pipe into an output-limiting command anywhere on the line states no Dump and
    no Noisy (rules A, C, D, F), and still a Sweep (rule B: `| head` bounds the display of a
    sweep, not the sweep)."""
    for tail in ("Select-Object -First 20", "select -Last 5", "Measure-Object -Line",
                 "measure", "Sort-Object", "sort", "Get-Unique", "Group-Object", "group",
                 "ForEach-Object { $_.Length }", "% { $_ }", "ConvertFrom-Json",
                 "head -20", "tail -5", "wc -l", "grep -c foo", "sed -n 1,5p", "jq ."):
        for cmd in ("pytest -q", "git log", "Get-Content big.log", "python -m pytest"):
            assert others(f"{cmd} | {tail}") == [], (cmd, tail, others(f"{cmd} | {tail}"))
        got = others(f"Get-ChildItem -Recurse | Select-String foo | {tail}")
        tally = tail.split()[0].lower() in ("measure-object", "measure")
        assert (got == []) == tally and (tally or isinstance(got[0], vp.Sweep)), (tail, got)
    for tail in ("Select-String FAIL", "Where-Object { $_ -match 'x' }", "Out-String",
                 "Tee-Object log.txt", "findstr FAIL", "grep FAIL", "Out-Host"):
        got = others(f"pytest -q | {tail}")
        assert len(got) == 1 and got[0].kind == gate_kinds.BASH_BUILD, (tail, got)
    # Whole-line, like the Bash gate's: a bound on one statement covers the line.
    assert others("git log | select -First 5; pytest") == []


LET_THROUGH = [
    "Get-Content $file", "Get-Content \"$env:USERPROFILE\\big.py\"", "Get-Content $HOME\\big.py",
    "Get-Content (Join-Path $d big.py)", "Get-Content @args", "Get-Content big.py -TotalCount $n",
    "Get-Content a.py, b.py", "Get-Content a.py,b.py", "Get-Content *.py",
    "Get-Content -Path src\\*.py", "Get-Content big.py other.py",
    "Get-Content big.py -Wait", "Get-Content big.py -Tail 10 -Wait",
    "Get-Content big.py -Stream Zone.Identifier", "Get-Content big.py -AsByteStream",
    "Get-Content big.py -Delimiter ';'", "Get-Content . -Filter *.py",
    "Get-Content big.py -TotalCount 5 -Tail 5", "Get-Content big.py -Raw -TotalCount 5",
    "Get-Content big.py -T 5", "Get-Content big.py -NoSuchSwitch", "Get-Content -Path",
    "Get-Content big.py -Path other.py", "Get-Content",
    "$text = Get-Content big.py", "$a, $b = Get-Content big.py",
    "Get-Content big.py > copy.py", "Get-Content big.py >> copy.py",
    "Get-Content big.py *> all.txt", "Get-Content big.py 1> out.txt",
    "Get-Content big.py | Set-Content copy.py", "Get-Content big.py | Out-File copy.py",
    "Get-Content big.py | Select-String foo", "Get-Content big.py | Where-Object { $_ }",
    "Get-Content big.py | ForEach-Object { $_.Trim() }", "Get-Content big.py | Measure-Object",
    "Get-Content big.py | Select-Object -SkipLast 5", "Get-Content big.py | select -Unique",
    "Get-Content big.py | select -First 5 -Last 5", "Get-Content big.py | select -Skip 5 -Last 5",
    "Get-Content big.py | select Length", "Get-Content big.py | select -ExpandProperty Length",
    "Get-Content big.py | select -First $n", "Get-Content big.py | select -Index 5..9",
    "Get-Content big.py | Out-String -Width 200", "Get-Content big.py | ConvertFrom-Json",
    "(Get-Content big.py).Count", "(Get-Content big.py).Length",
    "(Get-Content big.py -Raw).Length", "(Get-Content big.py) -join ''",
    "(Get-Content big.py)[$a..$b]", "(Get-Content big.py)[-9..-5]",
    "(Get-Content big.py)[0..9+20..29]", "(Get-Content big.py; 1)[0]", "& (Get-Content big.py)",
    "[IO.File]::ReadAllText('big.py')", "[System.IO.File]::ReadAllLines(\"big.py\")",
    "foreach ($f in 'big.py') { Get-Content $f }", "if (Test-Path big.py) { Get-Content big.py }",
    "1..3 | ForEach-Object { Get-Content big.py }", "Invoke-Command { Get-Content big.py }",
    "powershell -Command \"Get-Content big.py\"", "cmd /c type big.py",
    "Write-Output 'Get-Content big.py'",
    "'Get-Content' big.py", "more /E big.py", "more +100 big.py", "more",
    "Get-Content big.py --% raw", "sed -n '1,5p;d' big.py", "head -c 100 big.py",
    "Get-Item big.py", "Test-Path big.py", "Get-ChildItem big.py",
    "Import-Csv big.csv", "Select-String foo big.py",
]


def g6_what_it_lets_through():
    """G-6: the forms the parser deliberately states no View for (its docstring's list):
    when it cannot be sure a command is a view of one file's lines, there is no fact and the
    command runs. A false denial is worse than a miss."""
    for cmd in LET_THROUGH:
        assert views(cmd) == [], (cmd, views(cmd))


def g7_parameters_bind_as_powershell_binds_them():
    """G-7: exact names, aliases and unambiguous prefixes in any case; an ambiguous or
    unknown parameter, one given twice, or a missing value binds nothing."""
    toks = lambda text: ps.statements(text)[0][0].toks[1:]   # noqa: E731
    bound = ps.bind(toks("x -PATH a.py -tot 5 -ea Stop -Raw"), ps._CONTENT)
    assert {k: getattr(v, "text", v) for k, v in bound.items()} == {
        "path": "a.py", "totalcount": "5", "erroraction": "Stop", "raw": True}
    for good, name in (("-Head 5", "totalcount"), ("-First 5", "totalcount"),
                       ("-Last 5", "tail"), ("-ta 5", "tail"), ("-LP a", "literalpath"),
                       ("-PSPath a", "literalpath"), ("-li a", "literalpath"),
                       ("-TotalCount:5", "totalcount"), ("-en utf8", "encoding")):
        assert list(ps.bind(toks("x " + good), ps._CONTENT)) == [name], good
    for bad in ("-T 5", "-F x", "-Nope", "-Path a -Path b", "-TotalCount", "-TotalCount -Raw",
                "a b", "-Raw:x", "-E utf8"):
        assert ps.bind(toks("x " + bad), ps._CONTENT) is None, bad
    assert list(ps.bind(toks("x -r -filt *.py"), ps._CHILDITEM)) == ["recurse", "filter"]
    assert ps.bind(toks("x -r -fi *.py"), ps._CHILDITEM) is None, "-fi: Filter or File"
    assert list(ps.bind(toks("x -s"), ps._CHILDITEM)) == ["recurse"]
    assert ps.bind(toks("x -re"), ps._CHILDITEM) is None, "-re: Recurse or ReadOnly"
    assert list(ps.bind(toks("x -f 5"), ps._SELECT)) == ["first"]
    assert ps.bind(toks("x -s 5"), ps._SELECT) is None, "-s: Skip, SkipLast or SkipIndex"
    assert list(ps.bind(toks("x -Skip 5"), ps._SELECT)) == ["skip"], "an exact name wins"


def g8_no_input_makes_it_raise():
    """G-8: the parser yields facts or nothing, for any text. A gate that raises would be
    caught and allowed anyway (P-5), but a parser that raised on common input would silently
    stop gating it."""
    seeds = LET_THROUGH + [
        "", " ", "\n", ";", "|", "||", "&&", "&", "& &", "|;|", "`", "``", "a`", "$", "$$", "@",
        "@@", ",", ",,", "a,", ",a", "(", ")", "()", "{}", "[]", "[", "]", "(()", "{{}", "'",
        '"', "''", '""', "'''", "#", "<#", "<# x", "#>", ">", ">>", "2>", "2>&1", "<", "--%",
        "gc", "gc ''", "gc '' | select", "() | select -First 5", "()[0]", "(gc)[0]", "(;)[0]",
        "((gc a.py))[0]", "(gc a.py)[", "(gc a.py)[]", "(gc a.py)[,]", "(gc a.py)[..]",
        "gc a.py | select -Index", "gc a.py | select -Index ()", "gc a.py | select -First -1",
        "gc a.py -TotalCount 99999999999999999999", "gc a.py | | select", "gc a.py |",
        "| gc a.py", "gc\ta.py\r\n", "gc a.py\x00", "gc \u00e9\u4e2d.py", "findstr", "findstr /s",
        "findstr /c:", "findstr /s /c: *", "rg", "grep -r", "git", "git log |", "cd", "cd;gc a",
        "pushd;popd;popd;gc a.py", "more", "sed", "head", "awk", "x" * 5000, "(" * 200,
        "(" * 3000 + "gc a.py" + ")" * 3000, "{" * 3000 + "}" * 3000,
        "gc " + "a.py | select -First 5 | " * 50 + "select -First 1",
    ]
    for seed in seeds:
        for cmd in (seed, seed + " | select -First 3", "cd sub; " + seed, seed + " # direct"):
            got = facts(cmd)
            assert all(type(f).__name__ in bash_gate.RULES for f in got), (cmd, got)


# ---- P: the gate, started as Claude Code starts it ---------------------------------------------
DAEMON_SOCK, DAEMON_PORT = gate_stubs.start_stub_daemon()
BALANCER_HTTPD, BALANCER_PORT = gate_stubs.start_stub_balancer()
GATE_HOME = os.path.join(SCRATCH, "home")
PORTS = dict(IGORLM_DAEMON_PORT=str(DAEMON_PORT), IGORLM_BALANCER_PORT=str(BALANCER_PORT),
             CLEW_STATE_HOME=os.path.join(SCRATCH, "clew-state"))
UP = gate_stubs.home_env(GATE_HOME, **PORTS)
DOWN = dict(UP, IGORLM_DAEMON_PORT=str(gate_stubs.free_port()))
BASH, POWERSHELL = "Bash", "PowerShell"
GATE_OF = {BASH: "bash", POWERSHELL: "powershell"}


def _aged(path, text, age_s=3600):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n") as f:
        f.write(text)
    old = time.time() - age_s
    os.utime(path, (old, old))
    return path


def _fixture():
    """FILES: big.c is 600 lines / 20 KB of source (rule G's, under rule A's floor), notes.md
    the same text as a doc, big.log a 75 KB non-source file (rule A's), huge.c a source file
    over locate's cap (rule A's too), src/ a directory to sweep; fresh/ was just written;
    cited/ and granted/ have journal records in EXEMPT's home; indexed/ is a clew-indexed
    git root."""
    d = os.path.join(SCRATCH, "files")
    source = "".join(f"int line_{i:04d} = {i};  /* fixture */\n" for i in range(1, 601))
    for rel in ("big.c", "notes.md", "sub/big.c", "cited/big.c", "granted/big.c",
                "src/a.c", "my dir/big.c"):
        _aged(os.path.join(d, *rel.split("/")), source)
    _aged(os.path.join(d, "fresh", "big.c"), source, age_s=0)
    _aged(os.path.join(d, "big.log"), "a line of a log the gate would rather digest\n" * 1700)
    _aged(os.path.join(d, "huge.c"), "// a source line of a file over locate's cap\n" * 5000)
    indexed = os.path.join(d, "indexed")
    os.makedirs(os.path.join(indexed, ".git"))
    _aged(os.path.join(indexed, "src", "a.c"), source)
    db = os.path.join(PORTS["CLEW_STATE_HOME"], "targets", "indexed-aaa111", "clew.db")
    os.makedirs(os.path.dirname(db))
    open(db, "w").close()
    with open(os.path.join(PORTS["CLEW_STATE_HOME"], "targets.json"), "w") as f:
        json.dump({"indexed-aaa111": {"db_path": db, "repo_path": indexed,
                                      "slug": "indexed-aaa111"}}, f)
    return d


FILES = _fixture()
EXEMPT_HOME = os.path.join(SCRATCH, "exempt-home")
gate_journal.write([gate_journal.record(gate_journal.CITE, os.path.join(FILES, "cited", "big.c"),
                                        90, 410, now=time.time() - 600),
                    gate_journal.record(gate_journal.GRANT, os.path.join(FILES, "granted"),
                                        now=time.time() - 300)],
                   state=os.path.join(EXEMPT_HOME, ".local", "state", "igorlm"))
EXEMPT = gate_stubs.home_env(EXEMPT_HOME, UP)


def gate(tool, cmd, cwd=FILES, env=None, argv=None, named=True):
    """(denial text or "", the process) of the shell gate for one command of `tool`, started
    as its registered hook is; `named` False leaves tool_name out of the input."""
    payload = {"tool_input": {"command": cmd, "description": "a test"}, "cwd": cwd}
    if named:
        payload["tool_name"] = tool
    p = subprocess.run(argv or gate_stubs.hook_argv(GATE_OF[tool]), input=json.dumps(payload),
                       capture_output=True, text=True, env=env or UP, timeout=60)
    assert p.returncode == 0, (cmd, p.returncode, p.stderr[-400:])
    text = ""
    if p.stdout:
        out = json.loads(p.stdout)["hookSpecificOutput"]
        assert out["hookEventName"] == "PreToolUse" and out["permissionDecision"] == "deny", out
        text = out["permissionDecisionReason"]
    return text, p


def call_of(text):
    """The IgorLM call a redirect names, whole: `mcp__igorlm__tool(arguments)`."""
    start = text.index("mcp__igorlm__")
    return text[start:text.index(") instead", start) + 1]


# (Bash command, PowerShell command, the rule's kind, the IgorLM tool, working directory)
PARITY = [
    ("sed -n '100,400p' big.c", "Get-Content big.c | Select-Object -Skip 99 -First 301",
     gate_kinds.BASH_VIEW, "locate", FILES),
    ("sed -n '100,400p' big.c", "(Get-Content big.c)[99..399]", gate_kinds.BASH_VIEW,
     "locate", FILES),
    ("head -n 300 big.c", "Get-Content big.c -TotalCount 300", gate_kinds.BASH_VIEW, "locate",
     FILES),
    ("head -n 300 big.c", "gc .\\big.c -Head 300", gate_kinds.BASH_VIEW, "locate", FILES),
    ("tail -n 300 big.c", "Get-Content -Path big.c -Tail 300", gate_kinds.BASH_VIEW, "locate",
     FILES),
    ("cat big.c", "Get-Content big.c", gate_kinds.BASH_VIEW, "locate", FILES),
    ("cat big.c", "type big.c", gate_kinds.BASH_VIEW, "locate", FILES),
    ("cat big.c", "Get-Content big.c -Raw", gate_kinds.BASH_VIEW, "locate", FILES),
    ("cat big.c", "more big.c", gate_kinds.BASH_VIEW, "locate", FILES),
    ("cat big.c | head -n 400 | tail -n 301",
     "Get-Content big.c | select -First 400 | select -Last 301", gate_kinds.BASH_VIEW,
     "locate", FILES),
    ("cd sub && sed -n '1,300p' big.c", "Set-Location sub; Get-Content big.c -TotalCount 300",
     gate_kinds.BASH_VIEW, "locate", FILES),
    ("sed -n '1,300p' 'my dir/big.c'", "Get-Content 'my dir\\big.c' -TotalCount 300",
     gate_kinds.BASH_VIEW, "locate", FILES),
    ("cat big.log", "Get-Content big.log", gate_kinds.BASH_CAT, "digest", FILES),
    ("cat huge.c", "Get-Content huge.c", gate_kinds.BASH_CAT, "digest", FILES),
    ("cat big.log | grep line", "Get-Content big.log | Select-String line", gate_kinds.BASH_CAT,
     "digest", FILES),
    ("grep -rn line_0042 src", "Get-ChildItem src -Recurse | Select-String line_0042",
     gate_kinds.BASH_GREP, "search", FILES),
    ("grep -rn 'int line' src | head -30",
     "gci -r src -Filter *.c | sls 'int line' | select -First 30", gate_kinds.BASH_GREP,
     "search", FILES),
    ("grep -rn line_0042 src", "findstr /s /n line_0042 src\\*.c", gate_kinds.BASH_GREP,
     "search", FILES),
    ("rg line_0042 src", "rg line_0042 src", gate_kinds.BASH_GREP, "search", FILES),
    ("grep -rn some_ident .", "Get-ChildItem . -Recurse | Select-String some_ident",
     gate_kinds.BASH_CLEW, "clew_digest", os.path.join(FILES, "indexed")),
    ("git log", "git log", gate_kinds.BASH_GITLOG, "run_and_digest", FILES),
    ("pytest -q", "pytest -q", gate_kinds.BASH_BUILD, "run_and_digest", FILES),
    ("python -m pytest tests -q", "python -m pytest tests -q", gate_kinds.BASH_BUILD,
     "run_and_digest", FILES),
    ("invoke build", "invoke build", gate_kinds.BASH_BUILD, "run_and_digest", FILES),
    ("cd sub; make", "cd sub; make", gate_kinds.BASH_BUILD, "run_and_digest", FILES),
]


def p1_a_powershell_command_is_redirected_exactly_as_its_bash_equivalent():
    """P-1: for every pair, both shells are denied, by the same rule (the analyzer's kind),
    naming the same IgorLM call with the same arguments (the path as this system spells it),
    and for a view the same lines; each text carries the gate mark and the escape hatch."""
    for bash_cmd, pwsh_cmd, kind, tool, cwd in PARITY:
        a, _ = gate(BASH, bash_cmd, cwd)
        b, _ = gate(POWERSHELL, pwsh_cmd, cwd)
        assert a and b, (f"not denied: bash {bool(a)} `{bash_cmd}`, "
                         f"powershell {bool(b)} `{pwsh_cmd}`")
        for text in (a, b):
            assert gate_kinds.denial_kind(text) == kind, (kind, text)
            assert f"mcp__igorlm__{tool}(" in text and "`# direct: <reason>`" in text, text
        assert call_of(a) == call_of(b), \
            f"{pwsh_cmd}\nbash       {call_of(a)}\npowershell {call_of(b)}"
        if kind == gate_kinds.BASH_VIEW:
            span = a[a.index(" ("):a.index("; views of")]
            assert span in b, f"{pwsh_cmd}: the lines differ\nbash {span}\npowershell {b}"
            assert b.startswith("`" + pwsh_cmd.split("; ")[-1] + "` "), b
    text, _ = gate(POWERSHELL, "Get-Content big.c")
    assert json.dumps(os.path.join(FILES, "big.c")) in text, text


def p2_what_the_gate_allows_in_bash_it_allows_in_powershell():
    """P-2: the exemptions are the rules', so they hold for both shells: a small range, a
    file that is not source, one being edited, cited or granted, a bounded pipe, a view the
    parser is not sure of, IgorLM down, the kill switch; and the knob moves both."""
    allowed = [
        ("sed -n '1,100p' big.c", "Get-Content big.c -TotalCount 100", None),
        ("sed -n '100,400p' notes.md", "Get-Content notes.md | select -Skip 99 -First 301", None),
        ("sed -n '100,400p' fresh/big.c", "Get-Content fresh\\big.c -TotalCount 400", None),
        ("sed -n '100,400p' cited/big.c", "(Get-Content cited\\big.c)[99..399]", EXEMPT),
        ("sed -n '100,400p' granted/big.c", "Get-Content granted\\big.c -TotalCount 400", EXEMPT),
        ("cat -n big.c | sed -n '1,60p'", "Get-Content big.c | Select-Object -First 60", None),
        ("cat big.c | grep line_0042", "Get-Content big.c | Select-String line_0042", None),
        ("cat big.log | head -50", "Get-Content big.log | Select-Object -First 50", None),
        ("cat big.log | wc -l", "Get-Content big.log | Measure-Object -Line", None),
        ("git log | head -20", "git log | Select-Object -First 20", None),
        ("git log -5", "git log -5", None),
        ("pytest -q | tail -20", "pytest -q | Select-Object -Last 20", None),
        ("grep -n line_0042 src/a.c", "Select-String line_0042 src\\a.c", None),
        ("grep -rc line_0042 src", "Get-ChildItem src -Recurse | Select-String line_0042 | "
                                   "Measure-Object", None),
        ("ls -la", "Get-ChildItem -Force", None),
        ("cat missing.c", "Get-Content missing.c", None),
        ("sed -n '100,400p' big.c", "Get-Content big.c -TotalCount 400", DOWN),
        ("git log", "git log", DOWN),
        ("pytest", "pytest", DOWN),
    ]
    for bash_cmd, pwsh_cmd, env in allowed:
        for tool, cmd in ((BASH, bash_cmd), (POWERSHELL, pwsh_cmd)):
            text, p = gate(tool, cmd, env=env)
            assert (text, p.stdout) == ("", ""), f"{tool} `{cmd}` was denied: {text}"
    for cmd in LET_THROUGH:
        text, p = gate(POWERSHELL, cmd.replace("big.py", "big.c"))
        assert text == "", f"`{cmd}` was denied: {text}"
    knob_home = os.path.join(SCRATCH, "knob-home")
    state = os.path.join(knob_home, ".local", "state", "igorlm")
    os.makedirs(state)
    for name, value in (("view-lines", 60), ("view-bytes", 1024)):
        with open(os.path.join(state, name), "w") as f:
            f.write(f"{value}\n")
    knob = gate_stubs.home_env(knob_home, UP)
    for tool, cmd in ((BASH, "sed -n '1,70p' big.c"), (POWERSHELL, "gc big.c -TotalCount 70")):
        assert gate(tool, cmd)[0] == "", f"{tool}: 70 lines pass at the defaults"
        text, _ = gate(tool, cmd, env=knob)
        assert "up to 60 lines pass" in text and "excerpt=True" in text, (tool, text)
    with open(os.path.join(state, view_policy_kill()), "w"):
        pass
    for tool, cmd in ((BASH, "cat big.c"), (POWERSHELL, "Get-Content big.c"),
                      (POWERSHELL, "pytest")):
        assert gate(tool, cmd, env=knob)[0] == "", f"{tool}: the kill switch allows `{cmd}`"


def view_policy_kill():
    return vp.KILL_SWITCH


def p3_the_direct_escape_is_the_same_grammar():
    """P-3: `#` starts a comment in PowerShell too, so the escape hatch is the Bash gate's:
    `# direct: <reason>` (or `- reason`, `(reason)`) bypasses every rule; a bare marker, a
    two-letter reason or the copied placeholder gets the one-line fix-it while IgorLM is up
    and passes while it is down; `# directory` is not the marker."""
    for cmd in ("Get-Content big.c # direct: need the exact lines to quote",
                "Get-Content big.log # direct - piping to a parser",
                "Get-ChildItem src -Recurse | Select-String line_0042 # direct (every raw hit)",
                "pytest -q # direct: watching it live",
                "git log # direct need full history",
                "$env:IGORLM_BYPASS = 1; Get-Content big.c"):
        assert gate(POWERSHELL, cmd)[0] == "", cmd
    for cmd in ("Get-ChildItem # direct", "Get-Content big.c # direct",
                "Get-ChildItem # direct: ok", "pytest # direct: <reason>"):
        text, _ = gate(POWERSHELL, cmd)
        assert text == gate_kinds.bare_direct_fixit() == gate(BASH, "ls # direct")[0], (cmd, text)
        assert gate_kinds.denial_kind(text) == gate_kinds.BASH_BARE_DIRECT
        assert gate(POWERSHELL, cmd, env=DOWN)[0] == "", f"{cmd}: passes while IgorLM is down"
    text, _ = gate(POWERSHELL, "Get-ChildItem src -Recurse | Select-String x # directory scan")
    assert gate_kinds.denial_kind(text) == gate_kinds.BASH_GREP, text


def p4_the_tool_name_picks_the_parser():
    """P-4: the hook input says which tool is about to run, and that picks the parser,
    whichever of the two scripts a matcher started; an input that names no tool is read as
    the tool the script is registered for. So a hand-made `Bash|PowerShell` matcher on either
    script still judges each command in its own shell's syntax."""
    bash_script, pwsh_script = gate_stubs.hook_argv("bash"), gate_stubs.hook_argv("powershell")
    assert bash_script != pwsh_script and launch.GATES["powershell"] == "powershell_gate.py"
    pwsh_only, bash_only = "Get-Content big.c -TotalCount 300", "head -n 300 big.c | cat -"
    assert views(pwsh_only, FILES) and not vp.bash_views(pwsh_only, FILES)
    for argv in (bash_script, pwsh_script):
        text, _ = gate(POWERSHELL, pwsh_only, argv=argv)
        assert gate_kinds.denial_kind(text) == gate_kinds.BASH_VIEW, (argv, text)
        text, _ = gate(BASH, "sed -n '100,400p' big.c", argv=argv)
        assert gate_kinds.denial_kind(text) == gate_kinds.BASH_VIEW, (argv, text)
    # Not named: each script reads its own shell. `sed -n 1,300p` is a view in both, so the
    # two are told apart by a command only one parser takes for a view.
    assert gate(POWERSHELL, pwsh_only, argv=pwsh_script, named=False)[0]
    assert gate(BASH, pwsh_only, argv=bash_script, named=False)[0] == ""
    assert gate(BASH, "tail -n +100 big.c", argv=bash_script, named=False)[0]
    text, _ = gate("Read", "sed -n '100,400p' big.c", argv=bash_script)
    assert text, "an input that names another tool is read as Bash, as before"
    assert sorted(bash_gate.GRAMMARS) == [BASH, POWERSHELL]


def p5_the_gate_fails_open():
    """P-5: powershell_gate.py copied alone (no package beside it), bash_gate.py copied alone
    and asked about a PowerShell command, junk on stdin, and an input with no command: the
    command runs, nothing is printed, exit 0."""
    lone = os.path.join(SCRATCH, "lone")
    os.makedirs(lone)
    for name in ("powershell_gate.py", "bash_gate.py"):
        shutil.copy(os.path.join(launch.gates_dir(), name), lone)
        argv = gate_stubs.script_argv(os.path.join(lone, name))
        text, p = gate(POWERSHELL, "Get-Content big.c", argv=argv)
        assert (text, p.stdout) == ("", ""), (name, p.stdout, p.stderr)
    for stdin in ("", "not json", "[1, 2]", "{}", '{"tool_name": "PowerShell"}',
                  '{"tool_name": "PowerShell", "tool_input": {"command": 7}}',
                  '{"tool_name": "PowerShell", "tool_input": {"command": "gc \'unbalanced"}}'):
        p = subprocess.run(gate_stubs.hook_argv("powershell"), input=stdin, text=True,
                           capture_output=True, env=UP, timeout=60)
        assert (p.returncode, p.stdout) == (0, ""), (stdin, p.returncode, p.stdout, p.stderr)


def p6_a_noisy_powershell_command_is_handed_over_as_a_bash_script():
    """P-6: run_and_digest runs bash, so the script a PowerShell test run is redirected to is
    the command in bash's quoting, its arguments as typed (a Windows path keeps its
    backslashes inside quotes); the reason shows the command as Claude typed it."""
    cases = [("python -m pytest tests\\test_a.py -q 2>&1",
              "python -m pytest 'tests\\test_a.py' -q"),
             ("& pytest.exe -k \"a and b\" 'my tests\\'",
              "pytest.exe -k 'a and b' 'my tests\\'"),
             ("PyTest -q", "PyTest -q")]
    for typed, script in cases:
        text, _ = gate(POWERSHELL, typed)
        assert text.startswith(f"`{typed}` is a build/test run"), text
        assert f"mcp__igorlm__run_and_digest(script: {json.dumps(script)}, " in text, text


def p7_the_powershell_path_costs_what_the_bash_path_costs():
    """P-7: 20 runs each, interleaved, of the gate as registered for each tool, on a view it
    must read a file for and then allow (IgorLM down). Printed, and judged against the Bash
    path measured in the same run: at most a quarter more plus 15 ms. (Measured on Windows:
    with Python's bytecode cache, as an install has it, the parser's import is 1.4 ms and a
    parse 0.04 ms, and the medians are equal within the noise; where the cache is off, as in
    this suite's runs, the parser is compiled on every call, 6 ms.) A machine under load
    slows both paths alike, so it does not fail this; an import that does not belong on the
    path does."""
    times = {BASH: [], POWERSHELL: []}
    commands = {BASH: "sed -n '100,400p' big.c",
                POWERSHELL: "Get-Content big.c | Select-Object -Skip 99 -First 301"}
    for _ in range(20):
        for tool, cmd in commands.items():
            start = time.perf_counter()
            text, _ = gate(tool, cmd, env=DOWN)
            times[tool].append((time.perf_counter() - start) * 1000)
            assert text == ""
    med = {tool: statistics.median(ms) for tool, ms in times.items()}
    print(f"  P-7: median Bash {med[BASH]:.1f} ms, PowerShell {med[POWERSHELL]:.1f} ms")
    assert med[POWERSHELL] <= med[BASH] * 1.25 + gate_stubs.budget_ms(15), med


TESTS = [g1_the_syntax_it_reads, g2_views_and_the_lines_they_select,
         g3_paths_resolve_like_powershell_would, g4_dumps_sweeps_and_noisy_commands,
         g5_bounded_is_the_bash_gates_notion, g6_what_it_lets_through,
         g7_parameters_bind_as_powershell_binds_them, g8_no_input_makes_it_raise,
         p1_a_powershell_command_is_redirected_exactly_as_its_bash_equivalent,
         p2_what_the_gate_allows_in_bash_it_allows_in_powershell,
         p3_the_direct_escape_is_the_same_grammar, p4_the_tool_name_picks_the_parser,
         p5_the_gate_fails_open,
         p6_a_noisy_powershell_command_is_handed_over_as_a_bash_script,
         p7_the_powershell_path_costs_what_the_bash_path_costs]

if __name__ == "__main__":
    failed = 0
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as e:
                failed += 1
                print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    finally:
        DAEMON_SOCK.close()
        BALANCER_HTTPD.shutdown()
        BALANCER_HTTPD.server_close()
        shutil.rmtree(SCRATCH, ignore_errors=True)
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed")
    sys.exit(1 if failed else 0)
