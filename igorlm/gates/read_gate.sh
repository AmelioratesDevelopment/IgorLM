#!/bin/bash
# igorlm-read-gate.sh — PreToolUse hook on Read (user-scope settings.json).
#
# The registered command path since 2026-08-20, kept so no settings migration is needed
# (feature_igorlm_share_boost FR-14). The decision lives beside it in read_gate.py (the
# whole-file rule, unchanged, and the ranged rule shared with the Bash gate through
# igorlm/view_policy.py). This shim only runs it on the system python3 and ALWAYS exits
# 0: a missing python3, a crash or any other failure lets the Read through (NFR-2).
#
# Created: 2026-08-20
dir=${BASH_SOURCE[0]%/*}
[ "$dir" = "${BASH_SOURCE[0]}" ] && dir=.
python3 "$dir/read_gate.py"
exit 0
