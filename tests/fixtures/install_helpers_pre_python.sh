# FROZEN: the reporting helpers and backup_file of install.sh exactly as shipped while the
# installer was bash (commit 9abf459, the last one). tests/test_hooks_lib.py RT-1 runs the
# frozen step 10 (install_step10_pre_hooks_lib.sh) with them, as the reference the Python
# installer's step 10 must match on Linux. Never edit it. It needs lib/hooks.sh sourced
# (backup_file calls hooks_backup) and CHECK, MISSING and WARNINGS set.
ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
todo() { printf '  \033[33m→\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31m✗\033[0m %s\n' "$*"; MISSING=1; }
# collision() is `bad`'s red ✗ without setting MISSING — a pre-existing-install collision
# (steps 3/6/7/8) is refused pending --force, but it is NOT the same condition as a missing hard
# prerequisite (step 1) and must not be reported as one in the closing summary.
collision() { printf '  \033[31m✗\033[0m %s\n' "$*"; WARNINGS=1; }
act()  { [ "$CHECK" = 1 ] && { todo "would: $*"; return 1; }; todo "$*"; return 0; }
BACKUP_DIR=$HOME/.local/state/igorlm/backups
backup_file() {
    [ -f "$1" ] || return 0                       # nothing to preserve
    local dest
    if dest=$(hooks_backup "$1" "$BACKUP_DIR"); then
        ok "backed up $(basename "$1") -> $dest"
        return 0
    fi
    todo "could not back up $1 — continuing (the edit below stages through a tmp file)"
    return 1
}
