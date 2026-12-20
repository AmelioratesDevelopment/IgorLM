# shellcheck shell=bash
#
# lib/doctrine.sh — how bash reaches the ONE definition of the IgorLM doctrine block in
# ~/.claude/CLAUDE.md: igorlm/claude_config.py.
#
# SOURCED, never executed: install.sh step 11 manages the block, and `igorlmctl update`
# reports on it, letting the installer refresh it only when it is a stale, well-formed
# managed block (otherwise update passes --no-doctrine). Both need the same markers and
# the same idea of what counts as "the doctrine is already there"; two copies of that drift,
# and a drifted copy is how a host ends up with the doctrine twice. So the classification
# lives in igorlm/claude_config.py, which igorlm/integration.py imports directly; every
# function here runs that file's CLI and adds nothing. Needs the system Python (3.11 or newer).
#
# The doctrine is recognized two ways:
#   managed   — between BEGIN_MARK and END_MARK, written by install.sh, safe to rewrite.
#   unmarked  — a hand-pasted copy, found by its heading OUTSIDE the markers. It has no
#               reliable end boundary, so it is never rewritten — the operator is told how
#               to remove it instead.
#
# Defines no behaviour on load; every name is a constant or a function.

# The marker text is load-bearing: every installed host already carries it. Never change it.
# Spelled out here for the callers that grep for the marker lines themselves (`igorlmctl
# update`); igorlm/claude_config.py holds the same two, and tests/test_claude_config.py pins
# them equal.
BEGIN_MARK="<!-- IGORLM:BEGIN (managed by install.sh — do not hand-edit between these markers) -->"
END_MARK="<!-- IGORLM:END -->"

# _claude_config ARGS... — igorlm/claude_config.py of the checkout this file lies in, on the
# system Python: python3, or python where that is its name (Windows, where Git for Windows'
# bash hands each path argument over in Windows form). The same lines stand in
# lib/hooks.sh, which is sourced without this file; tests/test_claude_config.py pins the two
# copies equal.
_CLAUDE_CONFIG_LIB=${BASH_SOURCE[0]}
case $_CLAUDE_CONFIG_LIB in /* | [A-Za-z]:[/\\]*) ;; *) _CLAUDE_CONFIG_LIB=$PWD/$_CLAUDE_CONFIG_LIB ;; esac
_claude_config() {
    local py=python3
    command -v python3 >/dev/null 2>&1 || py=python
    command -v "$py" >/dev/null 2>&1 || { echo "IgorLM: python3 is not on PATH, and lib/hooks.sh and lib/doctrine.sh run igorlm/claude_config.py on it" >&2; return 127; }
    "$py" "${_CLAUDE_CONFIG_LIB%[/\\]*}/../igorlm/claude_config.py" "$@"
}

# doctrine_block SRC — the managed block exactly as install.sh writes it.
doctrine_block() { _claude_config doctrine-block "$1"; }

# doctrine_marked DOC — the managed block(s) in DOC, markers included.
doctrine_marked() { _claude_config doctrine-marked "$1"; }

# doctrine_unmarked DOC — DOC with the managed block(s) removed.
doctrine_unmarked() { _claude_config doctrine-unmarked "$1"; }

# doctrine_block_current DOC SRC — true when DOC's managed block is exactly SRC's.
doctrine_block_current() { _claude_config doctrine-block-current "$1" "$2"; }

# doctrine_state DOC SRC — prints exactly one of:
#   absent           DOC does not exist
#   none             DOC holds no doctrine
#   unmanaged        an unmarked copy only (install refuses to append beside it)
#   managed-current  the managed block, identical to SRC
#   managed-stale    the managed block, older than SRC
#   duplicate        the managed block AND an unmarked copy outside it
doctrine_state() { _claude_config doctrine-state "$1" "$2"; }

# doctrine_advice STATE DOC — the one-line remediation for a state that needs the operator;
# prints nothing (and fails) for a state that does not.
doctrine_advice() { _claude_config doctrine-advice "$1" "$2"; }
