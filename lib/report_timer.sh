# shellcheck shell=bash
# lib/report_timer.sh — install.sh step 8b: the report refresh timer, kept in a library so its
# decisions and its file writes run for real in tests/test_install_check.py under a throwaway
# HOME with IGORLM_SKIP_SERVICES=1 (a full install.sh run is not testable; this is).
#
# On a headless host nobody opens the dashboard, so nothing ever builds its Performance report
# and a program that wants one has no safe way to ask. A systemd USER timer runs
# `igorlmctl performance --html --no-open --max-age 10` every 15 minutes
# (systemd/igorlm-report.{service,timer}), which keeps the report fresh and both transcript
# indexes warm. It is installed on a headless host only.
#
# The caller (install.sh) supplies:
#   REPO              the checkout this runs from
#   CHECK  FORCE      1 for --check (a dry run: nothing is written) / --force
#   NO_REPORT_TIMER   1 for --no-report-timer
#   ok todo collision act    its reporting functions (collision() sets WARNINGS)
# and the environment may carry IGORLM_REPORT_TIMER=on|off|auto (default auto) and
# IGORLM_SKIP_SERVICES=1 (write the files, make no systemctl call).
#
# Nothing here fails the install: everything is `todo` except a unit that points into another
# checkout, which is a `collision` refused without --force (the rule of steps 3, 6, 7 and 8).

RT_SERVICE=igorlm-report.service
RT_TIMER=igorlm-report.timer

report_timer_dir() { printf '%s\n' "$HOME/.config/systemd/user"; }

# report_timer_masked — true when the user masked the timer or the service
# (`systemctl --user mask` links the unit to /dev/null). A mask is the user's decision and is
# never written through or removed.
report_timer_masked() {
    local dir name
    dir=$(report_timer_dir)
    for name in "$RT_SERVICE" "$RT_TIMER"; do
        if [ -L "$dir/$name" ] && [ "$(readlink "$dir/$name")" = /dev/null ]; then return 0; fi
    done
    return 1
}

# report_timer_decide — sets RT_DECISION to "install" when this host should get the timer, else
# to "skip" after a `todo` line saying why not. auto = the host is headless (igorlmctl
# headless, the desktop rule), on = always, off / --no-report-timer = never.
report_timer_decide() {
    local mode=${IGORLM_REPORT_TIMER:-auto}
    RT_DECISION=skip
    case "$mode" in on | off | auto) ;; *)
        todo "unknown IGORLM_REPORT_TIMER='$mode' (use on, off or auto) — treated as auto"
        mode=auto ;;
    esac
    if [ "${NO_REPORT_TIMER:-0}" = 1 ]; then
        todo "report refresh timer skipped (--no-report-timer)"
    elif [ "$mode" = off ]; then
        todo "report refresh timer skipped (IGORLM_REPORT_TIMER=off)"
    elif report_timer_masked; then
        todo "report refresh timer masked by you ($(report_timer_dir)) — left alone (systemctl --user unmask $RT_TIMER to allow it)"
    elif [ "$mode" = auto ] && ! bash "$REPO/bin/igorlmctl" headless >/dev/null 2>&1; then
        todo "desktop host: no timer (the dashboard's Refresh covers it; IGORLM_REPORT_TIMER=on installs it anyway)"
    else
        RT_DECISION=install
    fi
}

# report_timer_units — write the unit pair, or say it is current. A unit that does not point
# into this checkout (the TRAILING SLASH on "$REPO/" is load-bearing, see
# install_desktop_entry) is a collision: refused without --force.
report_timer_units() {
    local dir name path foreign=0 current=1 want
    dir=$(report_timer_dir)
    for name in "$RT_SERVICE" "$RT_TIMER"; do
        path=$dir/$name
        if [ -f "$path" ] && ! grep -qF -- "$REPO/" "$path"; then
            foreign=1
            echo "  ⚠ pre-existing $name — $path does not point into this repo ($REPO):"
            grep -E '^(ExecStart|Documentation)=' "$path" 2>/dev/null | sed 's/^/      current: /'
        fi
    done
    if [ "$foreign" = 1 ] && [ "$FORCE" != 1 ]; then
        collision "report timer units collision — not overwritten (re-run with --force to replace them)"
        return 1
    fi
    if [ "$foreign" = 1 ]; then
        if [ "$CHECK" = 1 ]; then echo "      --force: would replace it"; else echo "      --force: replacing it"; fi
    fi
    for name in "$RT_SERVICE" "$RT_TIMER"; do
        want=$(sed "s#__REPO__#$REPO#g" "$REPO/systemd/$name")
        [ -f "$dir/$name" ] && [ "$(cat "$dir/$name" 2>/dev/null)" = "$want" ] || current=0
    done
    if [ "$current" = 1 ]; then
        ok "report timer units up to date"
    elif act "write $dir/$RT_SERVICE + $dir/$RT_TIMER$([ "${REFRESH:-0}" = 1 ] && echo " (not enabled or started here: --refresh)" || echo ", enable --now the timer and start one catch-up run")"; then
        mkdir -p "$dir"
        for name in "$RT_SERVICE" "$RT_TIMER"; do
            sed "s#__REPO__#$REPO#g" "$REPO/systemd/$name" > "$dir/$name"
        done
        ok "report timer units written"
    fi
}

# report_timer_enable — enable --now the timer and start one catch-up run (--no-block: the run
# is a cold index build after an update that changed the indexed code, and the installer must
# not wait for it). Also warns, and never changes anything, when the user manager would stop at
# logout (no linger), because the timer then only runs while the user is logged in.
report_timer_enable() {
    local linger
    [ "$CHECK" = 1 ] && return 0
    if [ "${IGORLM_SKIP_SERVICES:-0}" = 1 ]; then
        todo "IGORLM_SKIP_SERVICES=1 — the report timer was not enabled or started"
        return 0
    fi
    systemctl --user daemon-reload
    if systemctl --user enable --now "$RT_TIMER" >/dev/null 2>&1; then
        ok "report timer enabled (systemctl --user list-timers $RT_TIMER)"
        systemctl --user start --no-block "$RT_SERVICE" >/dev/null 2>&1 \
            && ok "started one catch-up run (journalctl --user -u igorlm-report.service)"
    else
        todo "could not enable the report timer — try: systemctl --user enable --now $RT_TIMER"
    fi
    if command -v loginctl >/dev/null 2>&1; then
        linger=$(loginctl show-user "${USER:-$(id -un)}" -p Linger --value 2>/dev/null)
        if [ "$linger" = no ]; then
            todo "⚠ Linger=no for ${USER:-$(id -un)}: the user manager stops at logout, so the timer only runs while you are logged in (not changed here; to keep it running: loginctl enable-linger ${USER:-$(id -un)})"
        fi
    fi
    return 0
}

# report_timer_step — the whole of step 8b: decide, write, enable.
report_timer_step() {
    report_timer_decide
    [ "$RT_DECISION" = install ] || return 0
    report_timer_units || return 0
    report_timer_enable
}
