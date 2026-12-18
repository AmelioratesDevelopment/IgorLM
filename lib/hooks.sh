# shellcheck shell=bash
#
# lib/hooks.sh — the ONE way IgorLM edits hooks in Claude Code's ~/.claude/settings.json.
#
# SOURCED, never executed: install.sh step 10 registers the Read, Bash and clew gates and the
# SubagentStart briefing through it; `igorlmctl uninstall` and the switch to the Claude Code
# plugin (igorlm/integration.py, `igorlmctl integration plugin`) remove them through it.
# hooks_table is the ONE list of those hooks. settings.json belongs to Claude Code and to
# everything else the operator runs, so every edit here is:
#   additive    — only our group is appended; nothing else is reordered or rewritten
#   idempotent  — a hook is identified by its exact command path; present means no edit
#   staged      — jq writes FILE.tmp, then mv; a failure removes the tmp and leaves FILE
#   backed up   — hooks_ensure copies FILE aside (hooks_backup) before its one edit
#   precise     — hooks_remove drops only entries whose command is ours, and prunes only
#                 the groups (and event) it emptied
#
# Needs jq (hooks_table does not). Defines no behaviour on load; every name is a function.

# hooks_table REPO — the hooks IgorLM wires into Claude Code for the checkout at REPO, one
# "event|matcher|command|name|label|timeout" line each. An empty matcher applies to every agent.
# The ONE table: install.sh step 10 registers it, retire (igorlm/integration.py) and
# `igorlmctl uninstall` remove it, and tests/test_plugin_package.py T-15 pins the plugin's
# claude-plugin/hooks/hooks.json to it. The clew gate (feature_offset_gaps_round2 FR-3.3) sends a
# direct clew dossier in an indexed repo to clew_digest; <state>/gates.off brakes every gate.
hooks_table() {
    local g="$1/igorlm/gates"
    printf '%s\n' \
        "PreToolUse|Read|$g/read_gate.sh|Read gate|igorlm read gate|10" \
        "PreToolUse|Bash|$g/bash_gate.py|Bash gate|igorlm bash gate|10" \
        "PreToolUse|mcp__(plugin_clew_)?clew__dossier|$g/clew_gate.py|Clew gate|igorlm clew gate|10" \
        "SubagentStart||$g/subagent_brief.py|SubagentStart briefing|igorlm subagent briefing|5"
}

# hooks_has FILE EVENT COMMAND — true when any EVENT group in FILE runs COMMAND.
hooks_has() {
    [ -f "$1" ] && jq -e --arg e "$2" --arg c "$3" \
        '[.hooks[$e][]?.hooks[]?.command // empty] | index($c)' "$1" >/dev/null 2>&1
}

# hooks_backup FILE DIR — copy FILE to a NEW DIR/<name>.<timestamp>.<random>.bak and print
# that path; fails (printing nothing) when it could not. Unique names, because step 10 backs
# up as often as three times in one second: the first copy must stay the pre-install file.
# A missing FILE needs no backup: success.
hooks_backup() {
    [ -f "$1" ] || return 0
    local dest
    mkdir -p "$2" 2>/dev/null || return 1
    dest=$(mktemp "$2/$(basename "$1").$(date +%Y%m%d-%H%M%S).XXXXXX.bak" 2>/dev/null) || return 1
    if ! cp -p "$1" "$dest" 2>/dev/null; then
        rm -f "$dest"
        return 1
    fi
    printf '%s\n' "$dest"
}

# _hooks_edit FILE JQ-ARGS... — apply one jq program to FILE through FILE.tmp + mv.
_hooks_edit() {
    local file="$1"
    shift
    if jq "$@" "$file" >"$file.tmp" && mv "$file.tmp" "$file"; then
        return 0
    fi
    rm -f "$file.tmp"              # jq or mv failed partway: never leave a stray tmp file
    return 1
}

# hooks_add FILE EVENT MATCHER COMMAND TIMEOUT LABEL — append one group running COMMAND to
# EVENT. An empty MATCHER omits the key, so the hook applies to everything (all agents).
hooks_add() {
    _hooks_edit "$1" --arg e "$2" --arg m "$3" --arg c "$4" --argjson t "$5" --arg l "$6" \
        '.hooks[$e] = ((.hooks[$e] // []) + [(if $m == "" then {} else {"matcher": $m} end)
            + {"hooks": [{"type": "command", "command": $c, "timeout": $t,
                          "statusMessage": $l}]}])'
}

# hooks_ensure FILE BACKUP_DIR EVENT MATCHER COMMAND TIMEOUT LABEL — register the hook
# unless FILE already runs COMMAND for EVENT. Creates FILE ({}) and its directory when
# absent, backs it up, then adds. Prints "present", or "added <backup path | ->"; fails
# when the edit failed (FILE is then unchanged).
hooks_ensure() {
    local file="$1" bdir="$2" bak
    shift 2
    if hooks_has "$file" "$1" "$3"; then
        echo present
        return 0
    fi
    mkdir -p "$(dirname "$file")" || return 1
    [ -f "$file" ] || echo '{}' >"$file" || return 1
    bak=$(hooks_backup "$file" "$bdir") || bak="-"
    hooks_add "$file" "$@" || return 1
    echo "added ${bak:--}"
}

# hooks_remove FILE EVENT COMMAND — drop every EVENT hook whose command is COMMAND. A group
# left with no hooks is dropped, and EVENT itself when it is left empty; groups that never
# ran COMMAND are not touched. Prints "absent" (no edit) or "removed"; fails when the edit
# failed (FILE is then unchanged).
hooks_remove() {
    if ! hooks_has "$1" "$2" "$3"; then
        echo absent
        return 0
    fi
    _hooks_edit "$1" --arg e "$2" --arg c "$3" \
        '.hooks[$e] |= map(if any(.hooks[]?; .command == $c)
                           then (.hooks |= map(select(.command != $c)))
                                | (if (.hooks | length) == 0 then empty else . end)
                           else . end)
         | if .hooks[$e] == [] then del(.hooks[$e]) else . end' || return 1
    echo removed
}
