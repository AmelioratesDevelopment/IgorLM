#!/usr/bin/env python3
"""igorlm-bash-gate.py — PreToolUse hook on the shell tools, Bash and PowerShell
(user-scope settings.json).

Redirects shell commands whose OUTPUT would be large and whose job is understanding —
not exact text — to the matching IgorLM tool. Measured 2026-08-26 over 14 days:
Bash was 12.3 MB of tool results vs 2.5 MB for Read, dominated by grep sweeps
(3.6 MB) and cat/sed file reads (2.6 MB) that the Read gate never sees.

FIT RULE (the user's constraint): the local model's window is small. A redirect
happens ONLY when the work is known or expected to fit; anything else falls
through to Claude untouched. Every deny names the exact call and the escape
hatch: append `# direct: <reason>` and Claude handles it itself.

TWO SHELLS, ONE POLICY. Claude Code's PowerShell tool (tool_name `PowerShell`, on Windows
the shell most commands go through) runs the same expensive commands in another syntax. A
parser per shell turns a command line into the same facts (view_policy: View, Dump, Sweep,
Noisy): this file's for Bash, igorlm/gates/pwsh_grammar.py for PowerShell, picked by the hook
input's tool_name. The rules below judge facts and never see which shell they came from, so
there is one policy; and a parser states a fact only when the text makes it certain, so a
command it cannot read runs (a false denial is worse than a miss). This script is the Bash
hook; powershell_gate.py, beside it, is the same gate registered for the PowerShell tool.

The rules, one function each, tried in order (feature_igorlm_share_boost A.7):
  G  a view of over 120 lines AND 6 KB (the defaults; view_policy's knob changes them) of
     one SOURCE file (sed -n / head / tail / cat /
     nl / awk NR, narrowed by any head/tail/sed -n pipes; in PowerShell Get-Content, more and
     Select-Object) -> locate (excerpt=True returns
     the lines in the same call), with
     igorlm/view_policy's exemptions (being edited, cited, granted, over locate's cap),
  A  cat (Get-Content) of a non-source file over 32 KB that fits the window -> digest,
  B  a recursive grep (Get-ChildItem -Recurse | Select-String, findstr /s) over a directory
     -> search (B1: a bare symbol in a clew-indexed repo -> clew_digest),
  C/D/F  journalctl / git log without a cap, a build or test run -> run_and_digest.

Always allowed: output-limiting pipes for A/C/D/F (head/tail/wc/sort/uniq/cut/awk/jq; in
PowerShell Select-Object, Measure-Object, Sort-Object and their kind),
`# direct: <reason>` (gate_kinds.direct_marker, the grammar the analyzer counts with; `#`
starts a comment in both shells), the
kill switch (<state>/gates.off), daemon or balancer down (probed only when a rule is about
to deny). A bare `# direct` (no reason) is refused with a one-line fix-it while IgorLM is
up (feature_igorlm_share_boost C.5, D-9) and passes while it is down. Exit 0 always — a
gate that errors would block the tool outright.

Created: 2026-08-26
"""
import json
import os
import collections
import re
import shlex
import sys

# The package is imported with the repo root appended to sys.path.
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(_REPO)                            # after the stdlib, never ahead of it
# The view rule, the message texts and the health probe. Without them (the gate copied
# alone) every command passes: fail open.
try:
    from igorlm import gate_kinds, view_policy
except Exception:
    gate_kinds = view_policy = None

# A pipe to an output-limiting tool bounds what LANDS in context, so it is still a
# valid bypass for rules A/C/D/F. It is NOT a bypass for rule B: `| head -30` bounds
# the DISPLAY of a recursive grep, not its sweep, and 30 raw hits still land in
# context instead of a distilled answer with citations. That hole let every sweep in
# a 2026-08-28 session through. Rule B now ignores this flag.
BOUNDED_RE = re.compile(r"\|\s*(head|tail|wc|sort|uniq|cut|awk|jq|grep\s+-c|sed\s+-n)\b")
_SEGMENT_RE = re.compile(r"\s*(?:&&|\|\||;|\n)\s*")
_PREFIXES = ("sudo", "env", "command", "time")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
CAT_FLOOR = 32768
_CAT_OPTS = frozenset({"-n", "-A", "-v", "-s"})


class _Inert(Exception):
    """IgorLM is not there to take the work (daemon or balancer down): allow everything."""


# One simple command of a line, as its fact is read from it: its text, the producer's argv (cut
# at a bare `|`), its tool, options and other args, the cwd after any `cd`, and whether the
# whole line pipes into an output-limiting tool. (collections, not typing: see view_policy.)
Seg = collections.namedtuple("Seg", "text argv tool opts args cwd bounded")


class Gate:
    """One run's lazy health and the redirect text that needs the window size."""

    def __init__(self):
        self.health = view_policy.Health()

    def budget(self):
        """The local window in chars; raises _Inert when the daemon or balancer is down."""
        tokens = self.health.budget_tokens() if self.health.daemon_up() else None
        if tokens is None:
            raise _Inert
        return int((tokens - 15000) * 3.3)       # same formula as server.py

    def redirect(self, tool, call, why_text):
        return gate_kinds.bash_redirect(tool, call, why_text, self.budget() // 1024)


def q(s):
    """`s` as a JSON string literal, as the redirect calls quote their arguments."""
    return json.dumps(s)


def clew_repo_for(path):
    """Nearest ancestor of `path` that is a git root AND has a clew index, else None.
    Grepping for a bare symbol in an indexed repo is the case clew answers in one
    call — callers, callees, definition, threads, locks — where grep returns hits.
    "Has an index" is clew_state.lookup: a registry entry for THIS path with its
    clew.db present. (The basename-prefix scan it replaces matched other checkouts'
    indexes — lib_component vs its .2nd/.3rd/.4th twins, verified 2026-10-09.)
    It must be the SAME rule clew_digest accepts, or the gate redirects grep to a tool that
    then refuses. clew_state is imported here, when a recursive grep found a git root, not at
    the top: only this rule needs it, and every Bash call would pay for it. Any failure (the
    gate copied alone, a broken checkout) means "not indexed": no clew redirect, never a
    crash — a gate that raises blocks Bash outright."""
    p = os.path.abspath(path)
    while True:
        if os.path.isdir(os.path.join(p, ".git")):
            try:
                from igorlm import clew_state
                return p if clew_state.lookup(p).indexed else None
            except Exception:
                return None
        nxt = os.path.dirname(p)
        if nxt == p:
            return None
        p = nxt



# ---- the Bash grammar: the facts a command line holds -----------------------------------------
def _producer_argv(text):
    """A simple command's words, cut at a BARE `|` token (judge the producer, not the
    bounding tail: a string split would cut inside a quoted pattern like "sntp|ntp_");
    [] when it cannot be split."""
    try:
        argv = shlex.split(text)
    except ValueError:
        return []
    return argv[:argv.index("|")] if "|" in argv else argv


def _seg(text, argv, cwd, bounded):
    """The Seg the facts are read from, a leading sudo/env/command/time stripped."""
    if argv[0] in _PREFIXES and len(argv) > 1:
        argv = argv[1:]
    opts = [a for a in argv[1:] if a.startswith("-")]
    return Seg(text, argv, argv[0], opts, [a for a in argv[1:] if a not in opts], cwd, bounded)


def segments(cmd, cwd, bounded):
    """The simple commands of `cmd`, `cd` followed so relative paths resolve like the shell
    would."""
    for text in _SEGMENT_RE.split(cmd):
        argv = _producer_argv(text.strip())
        if argv[:1] == ["cd"] and len(argv) > 1:
            cwd = view_policy.resolve(cwd, argv[1])
        elif argv:
            yield _seg(text.strip(), argv, cwd, bounded)


def _dump(seg, resolver):
    """The Dump of an unbounded `cat [-n|-A|-v|-s] FILE`, else None."""
    plain = seg.tool == "cat" and len(seg.args) == 1 and set(seg.opts) <= _CAT_OPTS
    return view_policy.Dump(resolver(seg.cwd, seg.args[0]), seg.text) \
        if plain and not seg.bounded else None


def _short_flag(opts, letter):
    return any(o.startswith("-") and not o.startswith("--") and letter in o[1:] for o in opts)


def _recursive(seg):
    return seg.tool == "rg" or bool({"-r", "-R", "--recursive"} & set(seg.opts)) \
        or _short_flag(seg.opts, "r")


def _counting(seg):
    """Count mode is a tally, not a sweep dump: the doctrine lets the SCRIPT count."""
    return "--count" in seg.opts or _short_flag(seg.opts, "c")


def _e_pattern(argv, args):
    """(pattern, other args) of a grep given `-e PATTERN`."""
    i = argv.index("-e")
    pattern = argv[i + 1] if i + 1 < len(argv) else None
    return pattern, [a for a in args if a != pattern]


def _grep_target(seg, resolver):
    """(pattern, the paths searched) of a grep/rg segment (rg with no path searches its cwd)."""
    if "-e" in seg.argv[1:]:
        pattern, args = _e_pattern(seg.argv, seg.args)
    else:
        pattern, args = (seg.args[0], seg.args[1:]) if seg.args else (None, [])
    return pattern, [resolver(seg.cwd, a) for a in args] or (
        [seg.cwd] if seg.tool == "rg" else [])


def _sweep(seg, resolver):
    """The Sweep of a recursive grep that prints its hits, else None. `| head` does not bound
    a sweep, so `bounded` is not asked."""
    if seg.tool not in ("grep", "rg", "egrep") or not _recursive(seg) or _counting(seg):
        return None
    pattern, targets = _grep_target(seg, resolver)
    return view_policy.Sweep(pattern, targets, seg.text) if pattern and targets else None


def _uncapped_journalctl(seg):
    return seg.tool == "journalctl" and not any(
        o in ("-n", "--lines", "-f", "--follow") or o.startswith(("--lines=", "-n"))
        for o in seg.opts)


def _uncapped_git_log(seg):
    return seg.tool == "git" and seg.args[:1] == ["log"] and not any(
        re.match(r"^-(n|\d+)$|^--max-count", o) or o == "--oneline" for o in seg.opts)


def _pytest_module(argv):
    return argv[0] in ("python", "python3") and "-m" in argv[1:3] and "pytest" in argv[1:4]


def _build_run(seg):
    return (seg.tool in ("pytest", "ninja", "make") or _pytest_module(seg.argv)
            or (seg.tool == "idf.py" and "build" in seg.args)
            or (seg.tool == "invoke" and seg.args[:1] == ["build"]))


def _noisy_kind(seg):
    """The noisy-command table, for both shells: the kind of an uncapped journalctl or git
    log, or of a build or test run, else None."""
    if _uncapped_journalctl(seg):
        return gate_kinds.BASH_JOURNALCTL
    if _uncapped_git_log(seg):
        return gate_kinds.BASH_GITLOG
    return gate_kinds.BASH_BUILD if _build_run(seg) else None


def _noisy(seg):
    """The Noisy of a segment the table names, when nothing bounds the line's output."""
    kind = None if seg.bounded else _noisy_kind(seg)
    return view_policy.Noisy(kind, seg.text, seg.text) if kind else None


def seg_fact(seg, resolver=None):
    """The one fact a simple command holds besides a view: a Dump, a Sweep or a Noisy, else
    None. `resolver` is the shell's rule for the file a name means (default: Bash's)."""
    resolver = resolver or view_policy.resolve
    return _dump(seg, resolver) or _sweep(seg, resolver) or _noisy(seg)


def bash_facts(cmd, cwd):
    """The facts of a Bash command line, in the order they are judged: every single-file
    view of the line (view_policy.bash_views), then each simple command's own fact."""
    yield from view_policy.bash_views(cmd, cwd)
    for seg in segments(cmd, cwd, bool(BOUNDED_RE.search(cmd))):
        fact = seg_fact(seg)
        if fact:
            yield fact


def _powershell_program(argv, text, script, cwd, bounded, piped):
    """What a program run from PowerShell holds (grep -r, rg, git log, pytest, ...): the
    Bash grammar's own reading of its arguments, so the noisy-command table and the sweep
    rule exist once. `script` is the command in bash's quoting: run_and_digest runs bash."""
    if piped:                                    # judge the producer, as _producer_argv does
        return None
    from igorlm.gates import pwsh_grammar
    fact = seg_fact(_seg(text, argv, cwd, bounded), pwsh_grammar.resolve)
    return fact._replace(script=script) if isinstance(fact, view_policy.Noisy) else fact


def powershell_facts(cmd, cwd):
    """The facts of a PowerShell command line (igorlm/gates/pwsh_grammar.py), the same kinds
    in the same order. The parser is imported here: a Bash call never pays for it."""
    from igorlm.gates import pwsh_grammar
    return pwsh_grammar.facts(cmd, cwd, _powershell_program)


# The shell tools the gate reads, by the tool_name Claude Code sends: tool -> its parser.
BASH, POWERSHELL = "Bash", "PowerShell"
GRAMMARS = {BASH: bash_facts, POWERSHELL: powershell_facts}


# ---- the rules: (fact, gate) -> denial text or None, whatever shell the fact came from --------
def rule_g_view(view, gate):
    """G: a large view of one source file -> locate (view_policy decides; D-4)."""
    verdict = view_policy.decide(view.path, view.steps, view_policy.BASH)
    if not verdict.deny:
        return None
    gate.budget()                                 # IgorLM down: _Inert, allow
    s = verdict.span
    return gate_kinds.bash_view(view.text, view.path, s.first, s.last, s.lines,
                                s.nbytes // 1024, view_policy.lines_max())


def _rule_g_judges(fp):
    """True when rule G covers this file: source that locate can take whole (FR-10). A
    source file over locate's cap stays rule A's, as before rule G existed."""
    return view_policy.is_source(fp) and os.path.getsize(fp) <= view_policy.locate_max_input()


def rule_a_cat(dump, gate):
    """A: a whole-file dump of a big file rule G does not judge, that fits the window ->
    digest."""
    fp = dump.path if dump.path and os.path.isfile(dump.path) else None
    size = os.path.getsize(fp) if fp and not _rule_g_judges(fp) else 0
    if size <= CAT_FLOOR or size > gate.budget():
        return None
    return gate.redirect("digest", f"paths: [{q(os.path.abspath(fp))}], question: \"...\"",
                         gate_kinds.why(gate_kinds.BASH_CAT, seg=dump.text, kb=size // 1024))


def _clew_redirect(sweep, gate, directory):
    """B1: a bare symbol searched for in a clew-INDEXED repo is a structural question."""
    repo = clew_repo_for(directory)
    if not (repo and _IDENT_RE.fullmatch(sweep.pattern)):
        return None
    return gate.redirect("clew_digest", f"question: \"...\", target: {q(repo)}, "
                         f"subject: {q(sweep.pattern)}",
                         gate_kinds.why(gate_kinds.BASH_CLEW, seg=sweep.text,
                                        pattern=sweep.pattern))


def rule_b_grep(sweep, gate):
    """B: a recursive search over a directory -> search (B1: clew_digest)."""
    dirs = [t for t in sweep.targets if t and os.path.isdir(t)]
    if not dirs:
        return None
    return _clew_redirect(sweep, gate, dirs[0]) or gate.redirect(
        "search", f"pattern: {q(sweep.pattern)}, paths: {q([os.path.abspath(d) for d in dirs])}, "
        f"question: \"...\"", gate_kinds.why(gate_kinds.BASH_GREP, seg=sweep.text))


def rule_cdf_big_output(noisy, gate):
    """C/D/F: journalctl or git log without a cap, a build or test run -> run_and_digest."""
    question = "did it pass; what failed and why?" if noisy.kind == gate_kinds.BASH_BUILD \
        else "..."
    return gate.redirect("run_and_digest",
                         f"script: {q(noisy.script)}, question: \"{question}\"",
                         gate_kinds.why(noisy.kind, seg=noisy.text))


RULES = {"View": rule_g_view, "Dump": rule_a_cat, "Sweep": rule_b_grep,
         "Noisy": rule_cdf_big_output}


def _command(inp):
    """(command, cwd) of a hook input; ("", "") when it is not one."""
    if not isinstance(inp, dict):
        return "", ""
    cmd = ((inp.get("tool_input") or {}).get("command") or "").strip()
    return cmd, inp.get("cwd") or os.getcwd()


def _grammar(inp, tool):
    """The parser for the shell tool a hook input is about: its `tool_name` (Claude Code
    sends it with every PreToolUse input), else `tool` (what the hook that started this run
    is registered for), else Bash's."""
    named = inp.get("tool_name") if isinstance(inp, dict) else None
    return GRAMMARS.get(named) or GRAMMARS.get(tool) or bash_facts


def _bypassed(cmd, reason_given):
    """No command, `# direct: <reason>`, IGORLM_BYPASS, or the kill switch."""
    return not cmd or reason_given or "IGORLM_BYPASS" in cmd or view_policy.killed()


def rule_bare_direct(gate):
    """A `# direct` without a reason -> the one-line fix-it, only while IgorLM is up (D-9):
    gate.budget() raises _Inert when the daemon or balancer is down, and the command runs."""
    gate.budget()
    return gate_kinds.bare_direct_fixit()


def _first_denial(facts, gate):
    """The first fact a rule denies, in the parser's order (rule G's views over the whole
    line, then rules A-F command by command); None when every one passes. The facts are read
    one at a time: a line is parsed no further than its first denial."""
    for fact in facts:
        text = RULES[type(fact).__name__](fact, gate)
        if text:
            return text
    return None


def reason(inp, tool=None):
    """The denial text for one hook input, or None to let the command run. `tool` names the
    shell tool when the input does not (see _grammar)."""
    if view_policy is None:
        return None
    cmd, cwd = _command(inp)
    marked, reason_given = gate_kinds.direct_marker(cmd)     # `#` is a comment in both shells
    if _bypassed(cmd, bool(reason_given)):
        return None
    if marked:
        return rule_bare_direct(Gate())
    return _first_denial(_grammar(inp, tool)(cmd, cwd), Gate())


def main(tool=None):
    """Read the hook input, print a deny when a rule fires; never raise, never block."""
    try:
        text = reason(json.load(sys.stdin.buffer), tool)  # bytes: UTF-8 on every system
    except Exception:                             # _Inert included: never block the tool
        return
    if text:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                                 "permissionDecision": "deny",
                                                 "permissionDecisionReason": text}}))


if __name__ == "__main__":
    main()
