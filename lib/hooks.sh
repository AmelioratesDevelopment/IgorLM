# shellcheck shell=bash
#
# lib/hooks.sh — how bash reaches the ONE way IgorLM edits hooks in Claude Code's
# ~/.claude/settings.json: igorlm/claude_config.py.
#
# SOURCED, never executed: install.sh step 10 registers the Read, Bash and clew gates and the
# SubagentStart briefing through it, and `igorlmctl uninstall` removes them through it. The
# rules (additive, idempotent by what a hook starts, backed up, atomic, precise) and the ONE
# list of the hooks live in igorlm/claude_config.py, which igorlm/integration.py imports
# directly; every function here runs that file's CLI and adds nothing, so bash and Python
# cannot disagree. Needs the system Python (3.11 or newer), not jq.
#
# COMMAND below is the command field of a hooks_table line, handed back as it was printed: the
# script's path on Linux. (Where a hook is registered as a program and its arguments, on
# Windows, the field holds them joined by tabs; igorlm/gates/launch.py says what each system
# registers.)
#
# Defines no behaviour on load; every name is a constant or a function.

# _claude_config ARGS... — igorlm/claude_config.py of the checkout this file lies in, on the
# system Python: python3, or python where that is its name (Windows, where Git for Windows'
# bash hands each path argument over in Windows form). The same lines stand in
# lib/doctrine.sh, which is sourced without this file; tests/test_claude_config.py pins the two
# copies equal.
_CLAUDE_CONFIG_LIB=${BASH_SOURCE[0]}
case $_CLAUDE_CONFIG_LIB in /* | [A-Za-z]:[/\\]*) ;; *) _CLAUDE_CONFIG_LIB=$PWD/$_CLAUDE_CONFIG_LIB ;; esac
_claude_config() {
    local py=python3
    command -v python3 >/dev/null 2>&1 || py=python
    command -v "$py" >/dev/null 2>&1 || { echo "IgorLM: python3 is not on PATH, and lib/hooks.sh and lib/doctrine.sh run igorlm/claude_config.py on it" >&2; return 127; }
    "$py" "${_CLAUDE_CONFIG_LIB%[/\\]*}/../igorlm/claude_config.py" "$@"
}

# hooks_table REPO — the hooks IgorLM wires into Claude Code for the checkout at REPO, one
# "event|matcher|command|name|label|timeout" line each. An empty matcher applies to every agent.
# On Linux the command is the path of the hook's script, the file to make executable.
hooks_table() { _claude_config hooks-table "$1"; }

# hooks_has FILE EVENT COMMAND — true when any EVENT group in FILE runs COMMAND.
hooks_has() { _claude_config hooks-has "$1" "$2" "$3" >/dev/null 2>&1; }

# hooks_backup FILE DIR — copy FILE to a NEW DIR/<name>.<timestamp>.<random>.bak and print
# that path; fails (printing nothing) when it could not. A missing FILE needs no backup:
# success.
hooks_backup() { _claude_config hooks-backup "$1" "$2" 2>/dev/null; }

# hooks_ensure FILE BACKUP_DIR EVENT MATCHER COMMAND TIMEOUT LABEL — register the hook
# unless FILE already runs COMMAND for EVENT. Creates FILE ({}) and its directory when
# absent, backs it up, then adds. Prints "present", or "added <backup path | ->"; fails
# when the edit failed (FILE is then unchanged).
hooks_ensure() { _claude_config hooks-ensure "$1" "$2" "$3" "$4" "$5" "$6" "$7"; }

# hooks_remove FILE EVENT COMMAND — drop every EVENT hook whose command is COMMAND. A group
# left with no hooks is dropped, and EVENT itself when it is left empty; groups that never
# ran COMMAND are not touched. Prints "absent" (no edit) or "removed"; fails when the edit
# failed (FILE is then unchanged).
hooks_remove() { _claude_config hooks-remove "$1" "$2" "$3"; }
