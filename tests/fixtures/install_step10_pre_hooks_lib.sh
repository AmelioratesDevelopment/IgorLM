# FROZEN: install.sh step 10 exactly as shipped before lib/hooks.sh (origin/main c77b9ae).
# tests/test_hooks_lib.py RT-1 runs it as the reference the refactored step must match for
# the two gates. Never edit it; a change here would make the regression test prove nothing.
echo "[10/11] Claude Code: gate hooks (FR-8, opt out with --no-hook)"
SETTINGS=$HOME/.claude/settings.json
for pair in "Read|$REPO/igorlm/gates/read_gate.sh|igorlm read gate" "Bash|$REPO/igorlm/gates/bash_gate.py|igorlm bash gate"; do
    IFS='|' read -r matcher gate label <<<"$pair"
    if [ "${HAVE_CLAUDE:-0}" = 0 ]; then
        todo "$matcher gate hook skipped (no Claude Code on this host)"
    elif [ "$NO_HOOK" = 1 ]; then
        todo "$matcher gate hook skipped (--no-hook)"
    elif [ -f "$SETTINGS" ] && jq -e --arg g "$gate" '[.hooks.PreToolUse[]?.hooks[]?.command // empty] | index($g)' "$SETTINGS" >/dev/null 2>&1; then
        ok "$matcher gate hook registered"
    elif act "register PreToolUse $matcher hook in $SETTINGS"; then
        mkdir -p "$HOME/.claude"; [ -f "$SETTINGS" ] || echo '{}' > "$SETTINGS"; chmod +x "$gate"
        backup_file "$SETTINGS"
        if jq --arg g "$gate" --arg m "$matcher" --arg l "$label" \
              '.hooks.PreToolUse = ((.hooks.PreToolUse // []) + [{"matcher":$m,"hooks":[{"type":"command","command":$g,"timeout":10,"statusMessage":$l}]}])' \
              "$SETTINGS" > "$SETTINGS.tmp" && mv "$SETTINGS.tmp" "$SETTINGS"; then
            ok "$matcher gate registered (review with /hooks)"
        else
            rm -f "$SETTINGS.tmp"     # jq or mv failed partway — never leave a stray tmp file behind
            bad "failed to update $SETTINGS"
        fi
    fi
done

