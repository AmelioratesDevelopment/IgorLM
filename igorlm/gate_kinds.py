"""gate_kinds — the ONE vocabulary between what the gates print and what the analyzer reads.

A gate's denial reaches Claude as text, and the effectiveness analyzer (eff_events) finds
the rule that fired by the phrases in that text. Until 2026-10-19 the phrases lived twice,
in each gate's message and in eff_events' _GATE_KINDS, and a reworded message would have
dropped out of the report in silence. Here are, once: the kind ids, the needles that
identify each kind (KINDS, first match wins, newest kinds first), and the message builders
the gates print (feature_igorlm_share_boost A.2). Every redirect carries GATE_MARK, which
is how the analyzer tells a gate denial from any other error. The clew gate's redirect of a
direct dossier to clew_digest is one more redirect kind, clew:dossier (feature_offset_gaps_
round2 FR-3.3), its text within DENIAL_MAX chars whenever the call's arguments allow.

The `# direct` escape has ONE grammar here too (C.5): direct_marker() is what the Bash gate
bypasses on and what the analyzer counts, so `# directory` is neither. A bare marker (no
reason) earns the one-line fix-it, which carries FIXIT_MARK and never GATE_MARK: it is its own
kind (bash:bare-direct) and never a redirect (is_redirect_kind), so R1, gate compliance and
R2 do not count it. reason_category() files a reason under one of REASON_CATEGORIES.

The `bash:` kinds name the shell gate's rules, not a shell: the same gate judges Claude
Code's PowerShell tool by the same rules (igorlm/gates/pwsh_grammar.py reads its syntax), so
a PowerShell command a rule redirects gets that rule's kind and its text, and `# direct` is
one grammar for both (`#` starts a comment in either). The ids are kept as they are: they
are keys in every effectiveness index already written.

Stdlib only, no package imports: the gates import it on the system python3.
"""
import json
import re

GATE_MARK = "Machine policy: offload"
READ, READ_RANGE, BASH_VIEW = "read", "read:range", "bash:view"
BASH_CLEW, BASH_GREP, BASH_CAT = "bash:clew", "bash:grep", "bash:cat"
BASH_JOURNALCTL, BASH_GITLOG, BASH_BUILD = "bash:journalctl", "bash:gitlog", "bash:build"
BASH_BARE_DIRECT = "bash:bare-direct"
CLEW_DOSSIER = "clew:dossier"                 # the clew gate (feature_offset_gaps_round2 FR-3.3)
FIXIT_MARK = "a bare `# direct` needs a reason"
DOSSIER_MARK = "is a direct clew dossier in an indexed repo"
DENIAL_MAX = 400               # the clew gate's text, unless its call + the shortest prose is longer
RANGE_MARK = "is a large line range"
VIEW_MARK = "views a large part of a source file"
# The one-call answer the view redirects name first (feature_offset_gaps_phase5 FR-2): asked
# to, locate returns the verified lines themselves, at most evidence.BLOCK_LINES (40) of them.
EXCERPT_HINT = ("Pass excerpt=True and the verified lines come back verbatim in that one call "
                "(up to 40), so no Read is needed.")
INSIST_HINT = ("Need this exact text to edit or quote it? Repeat this same Read; a repeat "
               "within 2 minutes passes.")

# (needles, kind): a text is of `kind` when it holds every needle. Order matters.
KINDS = (((DOSSIER_MARK,), CLEW_DOSSIER),
         ((RANGE_MARK,), READ_RANGE),
         ((VIEW_MARK,), BASH_VIEW),
         (("lines /", "understanding-reads"), READ),
         (("greps for the symbol",), BASH_CLEW),
         (("recursive search",), BASH_GREP),
         (("dumps",), BASH_CAT),
         (("journalctl",), BASH_JOURNALCTL),
         (("git log",), BASH_GITLOG),
         (("build/test run",), BASH_BUILD))

# Why a Bash rule fired, by kind: the opening sentence of bash_redirect()'s text.
WHY = {BASH_CAT: "`{seg}` dumps {kb} KB into context.",
       BASH_GREP: "`{seg}` is a recursive search whose raw hits would land in context.",
       BASH_CLEW: ("`{seg}` greps for the symbol `{pattern}` in a clew-INDEXED repo. Callers, "
                   "callees, definition, file:line span, thread and locks come back in ONE "
                   "call; grep returns hits you then have to read."),
       BASH_JOURNALCTL: "`journalctl` without a line cap.",
       BASH_GITLOG: "`git log` without a commit cap.",
       BASH_BUILD: "`{seg}` is a build/test run — you need the verdict, not the log."}


def gate_kind(text):
    """The gate rule a denial text came from, or "other"."""
    for needles, kind in KINDS:
        if all(n in text for n in needles):
            return kind
    return "other"


def why(kind, **fields):
    """WHY[kind] filled in (seg, kb, pattern as the template needs)."""
    return WHY[kind].format(**fields)


def _q(text):
    return json.dumps(text)


def _load_hint(tool):
    return f'load it via ToolSearch "select:mcp__igorlm__{tool}" if not yet loaded'


def bash_redirect(tool, call, why_text, budget_kb):
    """The Bash gate's redirect for rules A-F (since C.5 its escape names a reason)."""
    return (f"{why_text} {GATE_MARK} it to the local LLM — call mcp__igorlm__{tool}({call}) "
            f"instead ({_load_hint(tool)}). Large output is capped loudly and the raw file path "
            f"is returned. If this genuinely needs the raw output, won't fit the local window "
            f"(~{budget_kb} KB), or is interactive, re-run with `# direct: <reason>` appended "
            f"and handle it yourself.")


def read_whole(path, lines, kb, budget_kb, max_lines):
    """The Read gate's whole-file redirect: locate (with its excerpt) for WHERE, digest for HOW.
    `max_lines` is the view gate's line threshold, which the exact-text re-Read may use."""
    return (f"{path} is {lines} lines / {kb} KB. {GATE_MARK} big understanding-reads to the "
            f"local LLM. To find WHERE something is, call mcp__igorlm__locate(paths: "
            f'[{_q(path)}], question: "where is ..."). {EXCERPT_HINT} Otherwise Read only the '
            f"lines it returns. To understand the file, call mcp__igorlm__digest(paths: "
            f'[{_q(path)}], question: "...") (load either via ToolSearch '
            f'"select:mcp__igorlm__locate" or "select:mcp__igorlm__digest" if not yet '
            f"loaded; fast handles multi-part questions, use model: \"smart\" only for judgment "
            f"calls). It fits the local window ({kb} KB of ~{budget_kb} KB). Only if you need "
            f"EXACT text to edit a specific region, re-run Read with offset/limit on just that "
            f"region (up to {max_lines} lines).")


def read_range(path, first, last, lines, kb, max_lines):
    """The Read gate's ranged redirect (read:range): locate with its excerpt, then the insist
    escape. `max_lines` is the threshold in force (ranges up to it pass)."""
    return (f"{path} lines {first}-{last} {RANGE_MARK} ({lines} lines, {kb} KB; ranges of up to "
            f"{max_lines} lines pass). {GATE_MARK} understanding-reads to the local LLM — call "
            f'mcp__igorlm__locate(paths: [{_q(path)}], question: "where is ...") '
            f"({_load_hint('locate')}). {EXCERPT_HINT} Otherwise Read only the lines it returns. "
            f'For an overview call mcp__igorlm__digest(paths: [{_q(path)}], question: "..."). '
            f"{INSIST_HINT}")


def bash_view(seg, path, first, last, lines, kb, max_lines):
    """The Bash gate's rule G redirect (bash:view): locate with its excerpt, or
    `# direct: <reason>`. `max_lines` is the threshold in force (views up to it pass)."""
    return (f"`{seg}` {VIEW_MARK} ({path} lines {first}-{last}: {lines} lines, {kb} KB; views of "
            f"up to {max_lines} lines pass). {GATE_MARK} it to the local LLM — call "
            f'mcp__igorlm__locate(paths: [{_q(path)}], question: "where is ...") instead '
            f'({_load_hint("locate")}). {EXCERPT_HINT} Otherwise Read only the lines it '
            f"returns. If you need these exact lines anyway, re-run with "
            f"`# direct: <reason>` appended and handle it yourself.")


def _dossier_call(tool, root, subjects, qualified):
    """The redirect's call: clew_digest with the subject(s), or clew_explore for a walk."""
    args = f'question: "...", target: {_q(root)}'
    if tool == "clew_digest" and subjects:
        shown = subjects[0] if len(subjects) == 1 else subjects
        args += f", subject: {json.dumps(shown)}"
        args += f", qualified: {_q(qualified)}" if qualified else ""
    return f"mcp__igorlm__{tool}({args})"


# The clew gate's prose, longest first: the ToolSearch hint goes first, then the prose
# shrinks; the call's own arguments (target, subject, qualified) are never cut (gate M2).
_DOSSIER_PROSE = (
    ('This call {mark}. {gate} it to the local LLM: call {call} (ToolSearch '
     '"select:mcp__igorlm__{tool}" to load). To edit or quote the verbatim body, repeat '
     'this exact call within 2 minutes; the repeat passes.'),
    ('This call {mark}. {gate} it to the local LLM: call {call}. To edit or quote the '
     'verbatim body, repeat this exact call within 2 minutes.'),
    ('This call {mark}. {gate} it: call {call}. Verbatim body? Repeat this dossier within '
     '2 minutes.'))


def clew_dossier(root, subjects, depth=1, qualified=""):
    """The clew gate's redirect (clew:dossier): clew_digest with the root and the
    subject(s) (and `qualified`), or clew_explore for a walk (depth >= 2), then the repeat
    escape. The first prose that keeps the text within DENIAL_MAX chars; the arguments are
    never truncated or dropped, so a call too long for even the shortest prose (about 260
    chars of call) gets that prose over the cap."""
    tool = "clew_explore" if depth >= 2 else "clew_digest"
    call = _dossier_call(tool, root, [str(s) for s in subjects or []], qualified)
    texts = [p.format(mark=DOSSIER_MARK, gate=GATE_MARK, call=call, tool=tool)
             for p in _DOSSIER_PROSE]
    return next((t for t in texts if len(t) <= DENIAL_MAX), texts[-1])


# ---- the `# direct` grammar and its reasons (C.5, C.6) ----------------------------------------
REASON_MIN = 3                       # a reason has at least 3 characters, one of them alphanumeric
_MARKER_RE = re.compile(r"#\s*direct\b([^\n]*)", re.IGNORECASE)
_SEPARATORS = (":", "-", "\u2014", "\u2013")                 # colon, hyphen, em and en dash
_ALNUM_RE = re.compile(r"[^\W_]")
_PLACEHOLDER_RE = re.compile(r"<[^<>]*>")    # `<reason>` copied from a message is not a reason

VERBATIM, EDIT, SMALL, SIDE_EFFECT = "verbatim", "edit", "small", "side_effect"
IGORLM_UNFIT, CHECK, OTHER, BARE = "igorlm_unfit", "check", "other", "bare"
REASON_CATEGORIES = (VERBATIM, EDIT, SMALL, SIDE_EFFECT, IGORLM_UNFIT, CHECK, OTHER, BARE)
# (category, keywords): the first rule whose keywords occur in the reason wins.
_REASON_RULES = tuple((cat, re.compile(rx, re.IGNORECASE)) for cat, rx in (
    (IGORLM_UNFIT, r"interactive|\btty\b|won'?t fit|does(n'?t| not) fit|\bnot fit|"
                     r"too (big|large|long) for|context window|local window|binary|unfit|"
                     r"igorlm (is )?(down|off|unavailable|failing|failed|erroring)|offline|"
                     r"local (llm|model)|can'?t (be )?(offload|digest)|timed? ?out"),
    (SIDE_EFFECT, r"side[- ]?effect|install|restart|reload|\bstart(s|ed|ing)?\b|launch|"
                  r"deploy|mutat|\bwrit(e|es|ing)\b|\bcreat|\bdelet|\bremov|mkdir|chmod|"
                  r"git (commit|push|add|checkout|stash|reset)|\bkill|clean ?up|set ?up\b"),
    (EDIT, r"\bedit|modif|patch|refactor|replac|before (changing|editing)|to change"),
    (VERBATIM, r"exact|verbatim|quot|\braw\b|literal|precise|line numbers?|\bbytes?\b|"
               r"full (text|output|content|diff|file|log)|whole (file|output|diff)|\bdiff\b"),
    (SMALL, r"small|short|tiny|\bfew\b|brief|bounded|capped|limited|\bonly \d+|under \d+|"
            r"\d+[ -]?lines?\b|one[- ]?liner|single line|cheap|trivial"),
    (CHECK, r"check|verif|confirm|status|exist|sanity|validat|inspect|\btest|debug|\blook|"
            r"see if|whether")))


def _unwrap(rest):
    """The text after one marker without its optional separator (`:`, `-`, a dash) or its
    `(...)` parentheses."""
    text = rest.strip()
    if text[:1] == "(":
        return text[1:-1].strip() if text.endswith(")") else text[1:].strip()
    return text[1:].strip() if text[:1] in _SEPARATORS else text


def _reason(rest):
    """The reason in the text after one marker, or None: at least REASON_MIN characters, one
    of them alphanumeric, and never a `<placeholder>`."""
    text = _unwrap(rest)
    real = len(text) >= REASON_MIN and _ALNUM_RE.search(text)
    return text if real and not _PLACEHOLDER_RE.fullmatch(text) else None


def direct_marker(cmd):
    """(present, reason) of a command's `# direct` escape, for the Bash gate and the analyzer
    alike. The marker is `#`, optional spaces, `direct` as a whole word, in any case
    (`# directory` is not one); inside quotes it still counts. The first marker carrying a
    reason gives it; markers with none give (True, None), a bare marker."""
    present = False
    for match in _MARKER_RE.finditer(cmd or ""):
        present = True
        reason = _reason(match.group(1))
        if reason:
            return True, reason
    return present, None


def reason_category(reason):
    """The category of a `# direct` reason (one of REASON_CATEGORIES); "bare" without one."""
    if not reason:
        return BARE
    for category, keywords in _REASON_RULES:
        if keywords.search(reason):
            return category
    return OTHER


def bare_direct_fixit():
    """The Bash gate's one-line answer to a bare `# direct` while IgorLM is up (FR-25)."""
    return (f"IgorLM gate: {FIXIT_MARK}. End the command with `# direct: <why you need the "
            f"raw output>`, or drop the marker if no gate redirected this command.")


def denial_kind(text):
    """The kind of a gate's denial text: the redirect rule when it carries GATE_MARK, the
    bare-direct fix-it when it carries FIXIT_MARK, else None (not a gate denial)."""
    if GATE_MARK in text:
        return gate_kind(text)
    return BASH_BARE_DIRECT if FIXIT_MARK in text else None


def is_redirect_kind(kind):
    """True for a denial that redirected work to IgorLM: what R1, gate compliance and R2's
    after-a-redirect window count. The bare-direct fix-it is not a redirect (FR-27)."""
    return bool(kind) and kind != BASH_BARE_DIRECT
