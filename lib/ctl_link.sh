# lib/ctl_link.sh — the ~/.local/bin/igorlmctl link rules, sourced by install.sh (step 3) and
# bin/igorlmctl (`uninstall`), so the two sides cannot drift apart again
# (bug_release_install_fresh_findings D2: FR-7, FR-8).
#
#   ctl_link_ours LINK ROOT        0 when LINK is ROOT's link (uninstall removes only that)
#   ctl_link_stale LINK ROOT HOME  0 when LINK is a leftover IgorLM link that nothing live
#                                  claims (install replaces it without --force); otherwise 1,
#                                  with the reason on stdout
#
# Plain shell on purpose: uninstall must work without python3 (NFR-4). It uses readlink's -f and
# -m (GNU coreutils, as install.sh already does) and, for ctl_link_stale only, jq (else sed) to
# read the install pointer. When in doubt a link is NOT ours and NOT stale (NFR-6): the callers
# then keep it.

# _ctl_canon PATH — PATH with every symlink resolved, as far as it exists (readlink -m: a path
# whose tail is gone still gets an absolute, normalized spelling).
_ctl_canon() { readlink -m -- "$1" 2>/dev/null; }

# ctl_link_ours LINK ROOT — LINK is a symlink whose text is ROOT/bin/igorlmctl, or that
# resolves to the resolved ROOT's bin/igorlmctl (a release names <app>/current; a checkout may
# have been linked through a symlinked parent). A regular file or a copy is never ours.
ctl_link_ours() {
    local link=$1 root=$2 want got
    [ -L "$link" ] || return 1
    [ "$(readlink -- "$link")" = "$root/bin/igorlmctl" ] && return 0
    want=$(readlink -f -- "$root" 2>/dev/null) || return 1
    got=$(readlink -f -- "$link" 2>/dev/null) || return 1
    [ -n "$want" ] && [ "$got" = "$want/bin/igorlmctl" ]
}

# _ctl_pointer_root FILE — the "root" of the install pointer FILE (igorlm/integration.py
# writes it), empty when there is none. jq when present, else a plain-text read of the one key.
_ctl_pointer_root() {
    [ -f "$1" ] || return 0
    if command -v jq >/dev/null 2>&1; then
        jq -r '.root // empty' "$1" 2>/dev/null
    else
        sed -n 's/.*"root"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$1" 2>/dev/null | head -n 1
    fi
}

# _ctl_unit_names_tree UNIT_FILE TREE — 0 when an absolute word of the unit's ExecStart= or
# WorkingDirectory= lines resolves into TREE (TREE is canonical). Both sides resolved, with a
# separator boundary, so a sibling such as TREE2 never counts and a symlinked spelling does.
_ctl_unit_names_tree() {
    local line word words
    while IFS= read -r line || [ -n "$line" ]; do         # a last line with no newline too
        line=${line#"${line%%[![:space:]]*}"}             # leading blanks
        case "$line" in ExecStart=*|WorkingDirectory=*) ;; *) continue ;; esac
        read -r -a words <<<"${line#*=}"
        for word in "${words[@]}"; do
            word=${word#[-@+!]}                       # systemd's ExecStart prefixes
            case "$word" in /*) ;; *) continue ;; esac
            case "$(_ctl_canon "$word")/" in "$2"/*) return 0 ;; esac
            # An interpreter link such as .venv/bin/python resolves out of the tree; its
            # parent directory still says where it lives.
            case "$(_ctl_canon "${word%/*}")/" in "$2"/*) return 0 ;; esac
        done
    done <"$1"
    return 1
}

# ctl_link_stale LINK ROOT HOME — FR-8: LINK is stale when
#   (a) it is a symlink whose target (resolved; its text when it dangles) ends in
#       /bin/igorlmctl,
#   (b) that tree is an IgorLM tree (igorlm/launch.py beside bin/igorlmctl) or is gone,
#   (c) no install pointer (HOME/.local/state/igorlm/install.json) names an existing tree
#       other than ROOT, and
#   (d) no igorlm unit file (or drop-in) in HOME/.config/systemd/user names that tree.
# Otherwise it prints why it is not stale and returns 1.
ctl_link_stale() {
    local link=$1 root=$2 home=$3 target tree other unit
    if [ ! -L "$link" ]; then echo "it is not a symlink"; return 1; fi
    target=$(_ctl_canon "$link")
    case "$target" in
        ?*/bin/igorlmctl) tree=${target%/bin/igorlmctl} ;;
        *) echo "it names ${target:-an unreadable path}, not an IgorLM bin/igorlmctl"; return 1 ;;
    esac
    if [ -e "$tree" ] && [ ! -f "$tree/igorlm/launch.py" ]; then
        echo "$tree is not an IgorLM tree"; return 1
    fi
    other=$(_ctl_pointer_root "$home/.local/state/igorlm/install.json")
    if [ -n "$other" ] && [ -d "$other" ] && [ "$(_ctl_canon "$other")" != "$(_ctl_canon "$root")" ]; then
        echo "the install pointer names $other, an IgorLM install that is still there"; return 1
    fi
    for unit in "$home"/.config/systemd/user/igorlm.service \
                "$home"/.config/systemd/user/igorlm-balancer.service \
                "$home"/.config/systemd/user/igorlm.service.d/*.conf \
                "$home"/.config/systemd/user/igorlm-balancer.service.d/*.conf; do
        [ -f "$unit" ] || continue
        if _ctl_unit_names_tree "$unit" "$tree"; then
            echo "${unit#"$home"/.config/systemd/user/} still runs $tree"; return 1
        fi
    done
    return 0
}
