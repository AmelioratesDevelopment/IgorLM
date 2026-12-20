# shellcheck shell=bash
#
# lib/ctl_link.sh — how bash reaches the ONE rule for the ~/.local/bin/igorlmctl link:
# igorlm/ctl_link.py (bug_release_install_fresh_findings D2: FR-7, FR-8).
#
# SOURCED, never executed: install.sh step 3 asks it before it replaces a link. `igorlmctl
# uninstall` (igorlm/ctl.py) imports the same module directly, so the two sides cannot drift
# apart. Every function here runs that file's CLI and adds nothing, so bash and Python
# cannot disagree, on Linux or on Windows. Needs the system Python (3.11 or newer), as
# lib/hooks.sh and lib/doctrine.sh do.
#
#   ctl_link_ours LINK ROOT        0 when LINK is ROOT's link (uninstall removes only that)
#   ctl_link_stale LINK ROOT HOME  0 when LINK is a leftover IgorLM link that nothing live
#                                  claims (install replaces it without --force); otherwise 1,
#                                  with the reason on stdout
#
# When in doubt a link is NOT ours and NOT stale (NFR-6): the callers then keep it. That
# includes a missing Python: the functions then fail, with the reason on stdout or stderr.
#
# Defines no behaviour on load; every name is a constant or a function.

# _ctl_link ARGS... — igorlm/ctl_link.py of the checkout this file lies in, on the system
# Python: python3, or python where that is its name (Windows, where Git for Windows' bash
# hands each path argument over in Windows form).
_CTL_LINK_LIB=${BASH_SOURCE[0]}
case $_CTL_LINK_LIB in /* | [A-Za-z]:[/\\]*) ;; *) _CTL_LINK_LIB=$PWD/$_CTL_LINK_LIB ;; esac
_ctl_link() {
    local py=python3
    command -v python3 >/dev/null 2>&1 || py=python
    command -v "$py" >/dev/null 2>&1 || { echo "python3 is not on PATH, and lib/ctl_link.sh runs igorlm/ctl_link.py on it"; return 127; }
    "$py" "${_CTL_LINK_LIB%[/\\]*}/../igorlm/ctl_link.py" "$@"
}

# ctl_link_ours LINK ROOT — LINK is ROOT's link: its text is ROOT/bin/igorlmctl, or it
# resolves to the resolved ROOT's bin/igorlmctl. A regular file or a copy is never ours.
ctl_link_ours() { _ctl_link ours "$1" "$2"; }

# ctl_link_stale LINK ROOT HOME — FR-8: LINK names an IgorLM bin/igorlmctl (or a tree that is
# gone) that no live install pointer and no igorlm unit under HOME claims. Otherwise it
# prints why it is not stale and returns 1.
ctl_link_stale() { _ctl_link stale "$1" "$2" "$3"; }
