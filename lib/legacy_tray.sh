# shellcheck shell=bash
# lib/legacy_tray.sh — install.sh step 8a: retire the legacy GTK tray (feature_dashboard FR-17).
#
# IgorLM used to ship a Linux-only tray indicator (igorlm/tray.py), started at login by
# ~/.config/autostart/igorlm-tray.desktop. The dashboard replaced it (`igorlmctl open`, the
# /dashboard page, and the daemon's history scan), and its code is gone. An install from before
# that still has the autostart entry, which would fail at every login, and may still run a tray
# on old code. This step removes both. It is kept in a library so tests/test_tray_removal.py
# runs it for real under a throwaway HOME (a full install.sh run is not testable; this is).
#
# The caller (install.sh) supplies:
#   CHECK      1 for --check (a dry run: nothing is removed or stopped)
#   ok todo    its reporting functions
# and the environment may carry IGORLM_SKIP_SERVICES=1 (the tests' switch: no process is
# stopped). Nothing here fails the install.

# What a legacy tray's argv[1] looks like: an absolute path ending in /igorlm/tray.py, from
# any checkout. Matched as a shell glob against the argv word, never as a regex.
LEGACY_TRAY_GLOB='/*/igorlm/tray.py'

legacy_tray_autostart() { printf '%s\n' "$HOME/.config/autostart/igorlm-tray.desktop"; }

# legacy_tray_entry_is_ours FILE — true when FILE's Exec= line ends in /igorlm/tray.py, the
# only line install.sh ever wrote there (Exec=/usr/bin/python3 $REPO/igorlm/tray.py). An
# entry of the same name that starts anything else is not ours and is never removed.
legacy_tray_entry_is_ours() {
    local line
    line=$(grep -m1 '^Exec=' "$1" 2>/dev/null) || return 1
    case "$line" in *"/igorlm/tray.py") return 0 ;; esac
    return 1
}

# legacy_tray_pids [GLOB] — the PIDs (space-separated) of THIS user's legacy trays: processes
# whose argv is exactly `<python3> <path>`, with <path> matching GLOB (default
# LEGACY_TRAY_GLOB). Read from /proc/<pid>/cmdline and compared word by word, so a command
# line that merely CONTAINS a tray path (a shell, an editor, `python3 -c ...`) never matches.
# Fails (rc 2) when /proc cannot be read, so "cannot tell" is never reported as "none".
legacy_tray_pids() {
    local d glob=${1:-$LEGACY_TRAY_GLOB}
    local -a argv pids=()
    [ -r /proc/self/cmdline ] || return 2
    for d in /proc/[0-9]*; do
        [ -O "$d" ] || continue                                       # this user's only
        mapfile -d '' -t argv 2>/dev/null <"$d/cmdline" || continue  # exited meanwhile
        [ "${#argv[@]}" = 2 ] || continue
        # shellcheck disable=SC2254  # $glob is a pattern on purpose
        case "${argv[1]}" in $glob) ;; *) continue ;; esac
        case "${argv[0]##*/}" in python3 | python3.[0-9]*) pids+=("${d#/proc/}") ;; esac
    done
    echo "${pids[*]}"
}

# legacy_tray_wait_gone SECONDS [GLOB] — poll every 0.2 s until no legacy tray is left.
legacy_tray_wait_gone() {
    local i p
    for ((i = 0; i < $1 * 5; i++)); do
        p=$(legacy_tray_pids "${2:-}") || return 1
        [ -z "$p" ] && return 0
        sleep 0.2
    done
    p=$(legacy_tray_pids "${2:-}") || return 1
    [ -z "$p" ]
}

# legacy_tray_stop [GLOB] — SIGTERM every legacy tray, wait up to 5 s, then SIGKILL and wait
# 1 s. Fails if one is still alive, or if the process list cannot be read. A signal does not
# run the tray's own Quit (which also stopped the daemon), so the daemon stays up.
legacy_tray_stop() {
    local list
    local -a pids
    list=$(legacy_tray_pids "${1:-}") || return 1
    read -ra pids <<<"$list"
    [ "${#pids[@]}" -gt 0 ] || return 0
    kill -TERM "${pids[@]}" 2>/dev/null
    legacy_tray_wait_gone 5 "${1:-}" && return 0
    list=$(legacy_tray_pids "${1:-}") || return 1
    read -ra pids <<<"$list"
    [ "${#pids[@]}" -gt 0 ] && kill -KILL "${pids[@]}" 2>/dev/null
    legacy_tray_wait_gone 1 "${1:-}"
}

legacy_tray_autostart_step() {
    local entry
    entry=$(legacy_tray_autostart)
    if [ ! -e "$entry" ]; then
        ok "no legacy tray autostart entry"
    elif ! legacy_tray_entry_is_ours "$entry"; then
        todo "$entry does not start an IgorLM tray — left alone"
    elif [ "${CHECK:-0}" = 1 ]; then
        todo "would remove the legacy tray autostart entry ($entry)"
    elif rm -f "$entry"; then
        ok "removed the legacy tray autostart entry ($entry)"
    else
        todo "could not remove the legacy tray autostart entry $entry — delete it by hand"
    fi
}

legacy_tray_process_step() {
    local pids
    # The legacy tray was Linux-only (GTK); elsewhere there is none to find, and no /proc.
    [ "$(uname -s)" = Linux ] || return 0
    if ! pids=$(legacy_tray_pids "${1:-}"); then
        todo "cannot read the process list (/proc) — check by hand: pgrep -af igorlm/tray.py"
    elif [ -z "$pids" ]; then
        ok "no legacy tray running"
    elif [ "${CHECK:-0}" = 1 ]; then
        todo "would stop the legacy tray (pid $pids)"
    elif [ "${IGORLM_SKIP_SERVICES:-0}" = 1 ]; then
        todo "IGORLM_SKIP_SERVICES=1 — the legacy tray (pid $pids) left running"
    elif legacy_tray_stop "${1:-}"; then
        ok "stopped the legacy tray (pid $pids); the dashboard replaces it: igorlmctl open"
    else
        todo "⚠ the legacy tray (pid $(legacy_tray_pids "${1:-}")) survived SIGTERM and SIGKILL — stop it by hand"
    fi
}

# legacy_tray_step [GLOB] — the whole step. GLOB narrows the process match (the tests pass
# their own staged path); install.sh passes nothing, which means every checkout's tray.
legacy_tray_step() {
    legacy_tray_autostart_step
    legacy_tray_process_step "${1:-}"
}
