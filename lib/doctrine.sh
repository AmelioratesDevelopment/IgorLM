# shellcheck shell=bash
#
# lib/doctrine.sh — the ONE definition of the IgorLM doctrine block in ~/.claude/CLAUDE.md.
#
# SOURCED, never executed: install.sh step 11 manages the block, and `igorlmctl update`
# reports on it, letting the installer refresh it only when it is a stale, well-formed
# managed block (otherwise update passes --no-doctrine). Both need the same markers and
# the same idea of what counts as "the doctrine is already there"; two copies of that drift,
# and a drifted copy is how a host ends up with the doctrine twice.
#
# The doctrine is recognized two ways:
#   managed   — between BEGIN_MARK and END_MARK, written by install.sh, safe to rewrite.
#   unmarked  — a hand-pasted copy, found by its heading (DOCTRINE_SIGNATURE) OUTSIDE the
#               markers. It has no reliable end boundary, so it is never rewritten — the
#               operator is told how to remove it instead.
#
# Defines no behaviour on load; every name is a constant or a function.

# The marker text is load-bearing: every installed host already carries it. Never change it.
BEGIN_MARK="<!-- IGORLM:BEGIN (managed by install.sh — do not hand-edit between these markers) -->"
END_MARK="<!-- IGORLM:END -->"
# A heading line (any level, any case) naming the doctrine. A hand-pasted copy may spell the
# name in another case than the source does, hence case-insensitive. Headings only, so the
# phrase in running prose is not a match.
DOCTRINE_SIGNATURE='^#{1,6}[[:space:]]+prefer igorlm for token-heavy work'

# doctrine_block SRC — the managed block exactly as install.sh writes it.
doctrine_block() {
    printf '%s\n' "$BEGIN_MARK"
    cat "$1"
    printf '%s\n' "$END_MARK"
}

# doctrine_marked DOC — the managed block(s) in DOC, markers included.
doctrine_marked() {
    awk -v b="$BEGIN_MARK" -v e="$END_MARK" '$0==b{f=1} f{print} $0==e{f=0}' "$1"
}

# doctrine_unmarked DOC — DOC with the managed block(s) removed.
doctrine_unmarked() {
    awk -v b="$BEGIN_MARK" -v e="$END_MARK" '$0==b{skip=1} !skip{print} $0==e{skip=0}' "$1"
}

# doctrine_block_current DOC SRC — true when DOC's managed block is exactly SRC's.
doctrine_block_current() {
    [ "$(doctrine_marked "$1")" = "$(doctrine_block "$2")" ]
}

# doctrine_state DOC SRC — prints exactly one of:
#   absent           DOC does not exist
#   none             DOC holds no doctrine
#   unmanaged        an unmarked copy only (install refuses to append beside it)
#   managed-current  the managed block, identical to SRC
#   managed-stale    the managed block, older than SRC
#   duplicate        the managed block AND an unmarked copy outside it
doctrine_state() {
    local doc="$1" src="$2" loose
    [ -f "$doc" ] || { echo absent; return 0; }
    # grep -c, not -q: -q stops reading at the first match, which can SIGPIPE awk and, under
    # the callers' pipefail, turn a match into a failure on a large file.
    loose=$(doctrine_unmarked "$doc" | grep -Eic -- "$DOCTRINE_SIGNATURE")
    if ! grep -qF -- "$BEGIN_MARK" "$doc"; then
        if [ "${loose:-0}" -gt 0 ]; then echo unmanaged; else echo none; fi
    elif [ "${loose:-0}" -gt 0 ]; then
        echo duplicate
    elif doctrine_block_current "$doc" "$src"; then
        echo managed-current
    else
        echo managed-stale
    fi
}

# doctrine_advice STATE DOC — the one-line remediation for a state that needs the operator;
# prints nothing (and fails) for a state that does not.
doctrine_advice() {
    local heading='"Prefer IgorLM for token-heavy work"'
    case "$1" in
        unmanaged) echo "doctrine unmanaged: $2 has an unmarked $heading section, and install will not add a second copy beside it — back up $2, delete that old section by hand, then re-run: igorlmctl install" ;;
        duplicate) echo "doctrine duplicate: $2 has the managed block AND an unmarked $heading copy outside the IGORLM markers — back up $2, delete the unmarked copy by hand (keep the marked block), then run: igorlmctl install" ;;
        managed-stale) echo "doctrine stale: the managed block in $2 is older than this checkout's docs/claude-instructions.md — refresh it with: igorlmctl install" ;;
        *) return 1 ;;
    esac
}
