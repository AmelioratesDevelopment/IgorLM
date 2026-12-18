#!/usr/bin/env bash
# The LM Studio runtime round trip, observed without changing the selected kind
# (feature_lmstudio_management Phase 0 follow-up: V-3', V-4', V-5' and two dry runs, D-P0-3).
#
#   tests/lmstudio_observe.sh    logs to spike-results/lmstudio-observe-<time>.log; paste the
#                                summary to Claude
#
# Why: V-3..V-5 of tests/lmstudio_check.sh were skipped (every cuda12 version was installed), so
# IgorLM has never seen a runtime download, select or remove. Every step here asks first
# (answer n to skip it); nothing is pushed or committed, and IgorLM itself runs nothing.
#   D-1/D-2  dry runs: `runtime update --dry-run` and `runtime remove <old one> --dry-run`
#            (read-only: they show what would happen)
#   V-3'     downloads ONE runtime of a family IgorLM never selects (vulkan or CPU avx2), a few
#            hundred MB, watching where the bytes land; the selection must stay as it is
#   V-4'     selects another INSTALLED version of the selected family (cuda12 2.79.0), lets
#            IgorLM reload the chat model, reads which runtime folder the engine runs from,
#            then selects the original version back (the chat model is reloaded twice)
#   V-5'     removes what V-3' downloaded; the selection must stay as it is
# Run it with no Claude Code session busy. It refuses on the machine that serves LM Studio to
# others (lmstudio-loopback.socket).
set -u
if systemctl --user cat lmstudio-loopback.socket >/dev/null 2>&1; then
    echo "Refusing: this machine serves LM Studio to others (lmstudio-loopback.socket). Laptop only."; exit 2
fi
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RES="$REPO/spike-results"; mkdir -p "$RES"
LOG="$RES/lmstudio-observe-$(date +%Y%m%d-%H%M%S).log"
exec > >(trap '' INT; exec tee -a "$LOG") 2>&1
LMHOME=~/.lmstudio; LMS=$LMHOME/bin/lms; I=$LMHOME/.internal; B=$LMHOME/extensions/backends
step()  { printf '\n════════ %s ════════  (%s)\n' "$1" "$(date +%T)"; }
run()   { printf '\n$ %s\n' "$1"; eval "$1" </dev/null; printf '[rc=%s]\n' "$?"; }
ask()   { local a=; printf '\n>>> %s\n' "$1"; read -r -p '    answer: ' a </dev/tty; printf '[ANSWER] %s => %s\n' "$1" "$a"; ANSWER=$a; }
yesno() { local a=; printf '\n>>> %s [y/N] ' "$1"; read -r a </dev/tty; printf '[ANSWER] %s => %s\n' "$1" "${a:-n}"; [[ $a == [yY]* ]]; }
pause() { printf '\n>>> YOUR TURN: %s\n' "$*"; read -r -p '    press Enter when done ' _ </dev/tty; }
engines() { for p in $(pgrep -u "$(id -u)" -f 'extensions/backends/.*/llama-server'); do readlink /proc/$p/exe; done | sort | uniq -c; }
selection_same() { diff "$RES/bp-observe-before.json" $I/backend-preferences-v1.json && echo "selection unchanged"; }
# A typed name is passed as ONE argument, never through eval (a stray quote runs nothing).
lms_typed() { printf '\n$ lms'; printf ' %q' "$@"; printf '\n'; "$LMS" "$@" </dev/null; printf '[rc=%s]\n' "$?"; }
# A --dry-run is used only when this lms's help names it: an lms that ignored an unknown flag
# would really update or remove.
has_dry_run() { "$LMS" runtime "$1" --help 2>&1 </dev/null | grep -q -- '--dry-run'; }
# If the selection changed anyway, offer to put the original back.
offer_restore() {
    selection_same >/dev/null && return 0
    echo "THE SELECTION CHANGED:"; diff "$RES/bp-observe-before.json" $I/backend-preferences-v1.json
    if yesno "Select the original runtime back?"; then
        ORIG=$(python3 -c 'import json,sys;p=json.load(open(sys.argv[1]));print(p[0]["name"]+"@"+p[0]["version"])' "$RES/bp-observe-before.json" 2>/dev/null)
        [ -n "$ORIG" ] && lms_typed runtime select "$ORIG"
        selection_same
    fi
}
DU=
cleanup() { [ -n "$DU" ] && kill $DU 2>/dev/null; }
trap cleanup EXIT
trap 'exit 130' INT TERM            # Ctrl-C stops the script (the EXIT trap still cleans up)
echo "LM Studio runtime round trip (observe). Log: $LOG"

step "before: what is installed and selected"
run '$LMS runtime ls 2>&1'
run '$LMS runtime get --list 2>&1 | head -40'
run 'cat $I/backend-preferences-v1.json; echo'
run 'python3 -m json.tool $I/persistent-extension-pack-state.json 2>&1 | head -40'
run 'ls -la $I/temp-downloads $I/temp-downloads/extension-pack-downloads 2>&1 | head -20'
run 'engines'
cp -p $I/backend-preferences-v1.json "$RES/bp-observe-before.json"

step "D-1/D-2: dry runs (nothing changes)"
if yesno "Run 'runtime update --dry-run' and a 'runtime remove --dry-run' of an old, not selected runtime?"; then
    if has_dry_run update; then
        run '$LMS runtime update --dry-run 2>&1 | head -60'
    else
        echo "SKIPPED: this lms's 'runtime update --help' does not name --dry-run"
    fi
    if has_dry_run remove; then
        ask "Type an OLD, NOT selected runtime exactly as 'runtime ls' lists it (name@version), e.g. llama.cpp-linux-x86_64-avx2@2.11.0"
        OLDRM=$ANSWER
        [ -n "$OLDRM" ] && lms_typed runtime remove "$OLDRM" --dry-run
    else
        echo "SKIPPED: this lms's 'runtime remove --help' does not name --dry-run"
    fi
    offer_restore
fi

V3=
step "V-3': download one runtime of a family IgorLM never selects (a few hundred MB)"
if yesno "Download e.g. llama.cpp-linux-x86_64-vulkan-avx2@2.80.1 (or the CPU avx2@2.80.1) now?"; then
    ask "Type the runtime to download (full name@version; if it is refused, the script asks again)"
    V3=$ANSWER
    if [ -n "$V3" ]; then
        ( while sleep 2; do printf '[du] %s  %s\n' "$(date +%T)" "$(du -sb $B $I/temp-downloads $I/temp-downloads/extension-pack-downloads 2>/dev/null | tr '\n' ' ')"; done ) & DU=$!
        printf '\n$ lms runtime get %s   (interactive: answer its prompt yourself)\n' "$V3"
        $LMS runtime get "$V3" </dev/tty; RC=$?; printf '[rc=%s]\n' "$RC"
        if [ "$RC" != 0 ] && yesno "It did not work. Try another query form (e.g. llama.cpp:vulkan@2.80.1)?"; then
            ask "Type the other query"; V3=$ANSWER
            printf '\n$ lms runtime get %s\n' "$V3"
            $LMS runtime get "$V3" </dev/tty; printf '[rc=%s]\n' "$?"
        fi
        kill $DU 2>/dev/null; DU=
        run '$LMS runtime ls 2>&1'
        run 'ls -1 $B'
        offer_restore
    fi
fi

step "V-4': select another installed version of the SAME family, and back (the chat model reloads)"
if yesno "Select cuda12 2.79.0 (installed), reload the chat model on it, then select the original back?"; then
    run '$LMS runtime ls 2>&1'
    ask "Type the version to select, exactly as 'runtime ls' lists it (e.g. llama.cpp-linux-x86_64-nvidia-cuda12-avx2@2.79.0)"; NEW=$ANSWER
    ask "Type the CURRENTLY SELECTED runtime exactly as 'runtime ls' lists it (the ✓ one)"; OLD=$ANSWER
    run 'engines'
    lms_typed runtime select "$NEW"
    run 'cat $I/backend-preferences-v1.json; echo'
    run 'engines'
    pause "On the dashboard: Home → App Control → Unload LM Studio's models. Then make one IgorLM call (any digest) so IgorLM loads the chat model again."
    run 'engines'
    run '$LMS ps --json 2>/dev/null | python3 -c "import json,sys;[print(r.get(\"identifier\"),r.get(\"status\")) for r in json.load(sys.stdin)]"'
    yesno "Did the engine path above change to the selected version's folder (no LM Studio restart)?" || true
    lms_typed runtime select "$OLD"
    run 'cat $I/backend-preferences-v1.json; echo'
    run 'selection_same'
    pause "Unload the models again on the dashboard and make one more IgorLM call, so the chat model runs on the original runtime."
    run 'engines'
fi

step "V-5': remove what V-3' downloaded"
if [ -n "$V3" ] && yesno "Remove the runtime downloaded in V-3'?"; then
    ask "Type it exactly as 'runtime ls' lists it (name@version)"; RM=$ANSWER
    lms_typed runtime remove "$RM"
    run '$LMS runtime ls 2>&1'
    run 'ls -1 $B'
    offer_restore
fi

step "after"
run '$LMS runtime ls 2>&1'
run 'python3 -m json.tool $I/persistent-extension-pack-state.json 2>&1 | head -40'
step "summary"
echo "Done. Paste this terminal output to Claude (the full log: $LOG)."
