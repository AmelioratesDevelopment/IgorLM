# shellcheck shell=bash
# lib/legacy_tray.sh — what is left in shell of the legacy GTK tray's retirement
# (feature_dashboard FR-17): the one rule `igorlmctl uninstall` (bin/igorlmctl) sources.
#
# IgorLM used to ship a Linux-only tray indicator (igorlm/tray.py), started at login by
# ~/.config/autostart/igorlm-tray.desktop. The dashboard replaced it. The installer's step
# 8a, which removes that entry and stops a running tray, is igorlm/legacy_tray.py now (the
# installer is Python, one program for Linux and Windows), and its entry_is_ours() is this
# rule. This copy goes when `igorlmctl uninstall` asks that module too.

# legacy_tray_entry_is_ours FILE — true when FILE's Exec= line ends in /igorlm/tray.py, the
# only line the installer ever wrote there (Exec=/usr/bin/python3 $REPO/igorlm/tray.py). An
# entry of the same name that starts anything else is not ours and is never removed.
legacy_tray_entry_is_ours() {
    local line
    line=$(grep -m1 '^Exec=' "$1" 2>/dev/null) || return 1
    case "$line" in *"/igorlm/tray.py") return 0 ;; esac
    return 1
}
