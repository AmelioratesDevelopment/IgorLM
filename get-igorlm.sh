#!/bin/sh
#
# get-igorlm.sh — one command that downloads IgorLM and starts its installer, on Linux.
# On Windows: get-igorlm.ps1.
#
#   curl -fsSL https://raw.githubusercontent.com/AmelioratesDevelopment/IgorLM/main/get-igorlm.sh | sh
#
# It needs Claude Code, git and Python >= 3.11. It never asks for root and installs no
# package: a missing git is named with the command that installs it, and a missing or old
# Python by install.sh. LM Studio is the installer's to ask about: when none is found it
# offers to install LM Studio's headless engine with LM Studio's own installer.
#
#   1. The code: `git clone` into ~/IgorLM. A folder that already holds an installed IgorLM
#      is used as it is and never changed here (`igorlmctl update` is what updates it); one
#      that an earlier run only downloaded is brought up to date first.
#   2. The installer: that folder's install.sh, which does the rest and says what it did.
#
# This file only gets the code and starts the installer. Everything an install does is in
# igorlm/installer.py, ONE program for Linux and Windows. Run it again at any time: every
# part is idempotent.
#
# Environment (all optional):
#   IGORLM_GET_DIR    where the code goes (default ~/IgorLM)
#   IGORLM_GET_REF    the branch or tag to clone (default: the repository's default branch)
#   IGORLM_GET_REPO   the repository to clone
#   IGORLM_GET_ARGS   flags for the installer, e.g. --check (report, change nothing)
#
# Everything is in main(), called on the last line: a download cut short runs nothing.
main() {
    repo=${IGORLM_GET_REPO:-https://github.com/AmelioratesDevelopment/IgorLM.git}
    dir=${IGORLM_GET_DIR:-$HOME/IgorLM}
    say() { printf '[get-igorlm] %s\n' "$*"; }

    if ! command -v git >/dev/null 2>&1; then
        say "git was not found. Install it (Ubuntu: sudo apt install git) and run the same command again."
        say "IgorLM was not downloaded: the above is needed first."
        return 1
    fi

    if [ -f "$dir/install.sh" ]; then
        if [ -e "$dir/.git" ] && [ ! -e "$dir/.venv" ]; then
            # Downloaded by an earlier run that the installer ended before its first change.
            say "IgorLM's code is already in $dir and nothing is installed from it yet: getting the newest"
            git -C "$dir" pull --ff-only --quiet \
                || say "could not get the newest code (see above): going on with what is there"
        else
            say "IgorLM is already in $dir (not changed here: igorlmctl update is what updates it)."
        fi
    elif [ -e "$dir" ] && [ -n "$(ls -A "$dir" 2>/dev/null)" ]; then
        say "$dir exists and is not IgorLM. Move it away, or name another folder in IGORLM_GET_DIR, and run the same command again."
        return 1
    else
        say "downloading IgorLM into $dir"
        made=1; [ -e "$dir" ] && made=0
        if ! git clone ${IGORLM_GET_REF:+--branch "$IGORLM_GET_REF"} "$repo" "$dir"; then
            say "git clone of $repo failed (see above). Nothing was installed."
            return 1
        fi
        if [ ! -f "$dir/install.sh" ]; then
            # The clone worked, and what it brought has no installer. The folder is this
            # run's own doing: it goes again, so that the next run is not stopped by it.
            [ "$made" = 1 ] && rm -rf "$dir"
            say "the IgorLM that was downloaded (${IGORLM_GET_REF:-the default branch} of $repo) has no installer (install.sh). Nothing was installed and the download was removed. Name a version that has one in IGORLM_GET_REF and run the same command again."
            return 1
        fi
        # This folder is this script's doing, so `igorlmctl uninstall --all` may remove it.
        echo get-igorlm > "$dir/.git/igorlm-fetched"
    fi

    say "starting the installer: $dir/install.sh ${IGORLM_GET_ARGS:-}"
    # The flags are words: split on spaces on purpose. Piped into sh, this script's own text
    # is the standard input: the installer gets the terminal instead, where there is one, so
    # that it can ask (it offers to install LM Studio's headless engine when none is found).
    # shellcheck disable=SC2086
    if [ ! -t 0 ] && [ -t 1 ] && (exec < /dev/tty) 2>/dev/null; then
        sh "$dir/install.sh" ${IGORLM_GET_ARGS:-} < /dev/tty
    else
        sh "$dir/install.sh" ${IGORLM_GET_ARGS:-}
    fi
    rc=$?
    if [ "$rc" -ne 0 ]; then
        say "IgorLM is not installed yet (the installer ended with exit code $rc): what to do is above."
    fi
    return "$rc"
}

main
