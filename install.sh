#!/bin/sh
#
# install.sh — set up IgorLM (local-LLM offload for Claude Code) from THIS checkout, or from
# an IgorLM release, on Linux. On Windows: install.cmd.
#
#   ./install.sh            do everything (idempotent — safe to re-run)
#   ./install.sh --check    report what is present / missing, change nothing
#   ./install.sh --help     every flag and environment variable, and what an install touches
#
# This file only finds Python and starts the installer. The installer itself is
# igorlm/installer.py, ONE program for Linux and Windows: every step, flag, message and exit
# code is there, so a fix made once applies to both systems.
#
# Requires Python >= 3.11 (igorlm/backends.py reads backends.toml with the stdlib `tomllib`,
# added in 3.11), as python3 on PATH and as /usr/bin/python3, which igorlm-balancer.service
# runs. Nothing here asks for root.
HERE=$(cd "$(dirname "$(readlink -f "$0" 2>/dev/null || printf '%s\n' "$0")")" && pwd) || exit 1
NEW_ENOUGH='import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'
PY=
for candidate in python3 python; do
    if "$candidate" -c "$NEW_ENOUGH" 2>/dev/null; then PY=$candidate; break; fi
done
if [ -z "$PY" ]; then
    found=$(python3 -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null) || found=
    if [ -n "$found" ]; then
        echo "python3 $found — IgorLM requires Python >= 3.11 (tomllib is stdlib only from 3.11 on; install a newer python3 and re-run)"
    else
        echo "python3 not found — IgorLM requires Python >= 3.11 (install python3 3.11 or newer and re-run)"
    fi
    # A dry run always exits 0 (README): it reports, and here there is nothing more to report on.
    for arg in "$@"; do
        if [ "$arg" = --check ]; then
            echo "[check] complete — nothing changed (the other steps need Python >= 3.11 to be checked)"
            exit 0
        fi
    done
    echo "missing hard prerequisites — install them and re-run"
    exit 1
fi
cd "$HERE" || exit 1
exec "$PY" -m igorlm.installer "$@"
