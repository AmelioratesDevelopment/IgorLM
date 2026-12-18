#!/usr/bin/env bash
# The LM Studio management laptop check (feature_lmstudio_management Phase 0, V-1..V-6).
#
#   tests/lmstudio_check.sh      logs to spike-results/lmstudio-<time>.log; paste the summary to Claude
#
# V-1 and V-2 only read. V-3..V-6 change LM Studio and each one asks first (answer n to skip):
#   V-3 downloads one extra runtime (a few hundred MB), V-4 selects it and back (the chat model is
#   reloaded), V-5 removes it again, V-6 quits LM Studio from IgorLM's dashboard and checks that
#   LM Link and the server settings survive the restart. Run it with no Claude Code session busy.
set -u
if systemctl --user cat lmstudio-loopback.socket >/dev/null 2>&1; then
    echo "Refusing: this machine serves LM Studio to others (lmstudio-loopback.socket). Laptop only."; exit 2
fi
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RES="$REPO/spike-results"; mkdir -p "$RES"
LOG="$RES/lmstudio-$(date +%Y%m%d-%H%M%S).log"
exec > >(trap '' INT; exec tee -a "$LOG") 2>&1
LMHOME=~/.lmstudio; LMS=$LMHOME/bin/lms; I=$LMHOME/.internal
step()  { printf '\n════════ %s ════════  (%s)\n' "$1" "$(date +%T)"; }
run()   { printf '\n$ %s\n' "$1"; eval "$1" </dev/null; printf '[rc=%s]\n' "$?"; }
ask()   { local a=; printf '\n>>> %s\n' "$1"; read -r -p '    answer: ' a </dev/tty; printf '[ANSWER] %s => %s\n' "$1" "$a"; ANSWER=$a; }
yesno() { local a=; printf '\n>>> %s [y/N] ' "$1"; read -r a </dev/tty; printf '[ANSWER] %s => %s\n' "$1" "${a:-n}"; [[ $a == [yY]* ]]; }
pause() { printf '\n>>> YOUR TURN: %s\n' "$*"; read -r -p '    press Enter when done ' _ </dev/tty; }
engines() { for p in $(pgrep -u "$(id -u)" -f 'extensions/backends/.*/llama-server'); do readlink /proc/$p/exe; done | sort | uniq -c; }
echo "LM Studio management check. Log: $LOG"

step "V-1: the CLI's runtime and daemon verbs (read-only; 'get --list' asks LM Studio's servers)"
run '$LMS --help 2>&1 | head -40'
run '$LMS runtime ls 2>&1'
run '$LMS runtime ls --help 2>&1'
run '$LMS runtime get --list 2>&1 | head -80'
run '$LMS runtime get --help 2>&1'
run '$LMS runtime update --help 2>&1'
run '$LMS runtime remove --help 2>&1'
run '$LMS runtime select --help 2>&1'
run '$LMS runtime survey 2>&1 | head -40'
run '$LMS daemon --help 2>&1'
run '$LMS daemon update --help 2>&1'

step "V-2: the desktop install and the settings files (read-only)"
run 'stat -c "%U:%G %a %n" /opt/LM-Studio /opt/LM-Studio/lm-studio'
run 'dpkg -S /opt/LM-Studio/lm-studio 2>&1'
run 'P=$(dpkg -S /opt/LM-Studio/lm-studio 2>/dev/null | cut -d: -f1); [ -n "$P" ] && dpkg-query -W -f="\${Package} \${Version}\n" "$P"'
run 'grep -m1 "\"version\"" /opt/LM-Studio/resources/app/package.json 2>&1'
run 'ls -la $I/staged-updates-app 2>&1'
run 'python3 -m json.tool $I/historical-version-info.json 2>&1 | head -40'
run 'python3 -m json.tool $I/http-server-config.json 2>&1'
run 'python3 -m json.tool $I/persistent-extension-pack-state.json 2>&1 | head -60'
run 'cat $I/backend-preferences-v1.json; echo'
run 'ls -la --time-style=full-iso $LMHOME/bin/lms $I/temp-downloads 2>&1 | head -20'
run 'for p in $(pgrep -u "$USER" -f /opt/LM-Studio/lm-studio); do readlink /proc/$p/exe; done | sort | uniq -c'

V3=
step "V-3: one runtime download, watched (a few hundred MB)"
if yesno "Download one extra runtime version now? (V-3..V-5 add it, select it and back, then remove it)"; then
    say_list=$($LMS runtime ls 2>/dev/null </dev/null)
    echo "$say_list"
    ask "From V-1's 'get --list' above, type ONE runtime to download that is NOT installed, of the same kind as the selected one (form: llama.cpp@<version>, e.g. llama.cpp@2.78.0)"
    V3=$ANSWER
    if [ -n "$V3" ]; then
        cp -p $I/backend-preferences-v1.json "$RES/bp-before.json"
        ( while sleep 2; do printf '[du] %s  %s\n' "$(date +%T)" "$(du -sb $LMHOME/extensions/backends $I/temp-downloads 2>/dev/null | tr '\n' ' ')"; done ) & DU=$!
        printf '\n$ lms runtime get %s   (interactive: answer its prompt yourself)\n' "$V3"
        $LMS runtime get "$V3" </dev/tty; printf '[rc=%s]\n' "$?"
        kill $DU 2>/dev/null
        run '$LMS runtime ls 2>&1'
        run 'diff "$RES/bp-before.json" $I/backend-preferences-v1.json && echo "selection unchanged"'
    fi
fi

step "V-4: select round trip (the chat model is reloaded)"
if [ -n "$V3" ] && yesno "Select the new runtime, reload the chat model on it, then select the old one back?"; then
    run '$LMS runtime ls 2>&1'
    ask "Type the NEW runtime exactly as 'runtime ls' lists it (name@version)"; NEW=$ANSWER
    ask "Type the CURRENTLY SELECTED runtime exactly as 'runtime ls' lists it (the ✓ one)"; OLD=$ANSWER
    run "\$LMS runtime select '$NEW' 2>&1"
    run 'cat $I/backend-preferences-v1.json; echo'
    run 'engines'
    run '$LMS ps --json 2>/dev/null | python3 -c "import json,sys;[print(r.get(\"identifier\"),r.get(\"status\")) for r in json.load(sys.stdin)]"'
    pause "Make one IgorLM call in Claude Code (any digest), or wait for IgorLM to reload the chat model."
    run 'engines'
    yesno "Did the engine path above change to the NEW runtime's folder (no LM Studio restart)?" || true
    run "\$LMS runtime select '$OLD' 2>&1"
    run 'cat $I/backend-preferences-v1.json; echo'
    run 'diff "$RES/bp-before.json" $I/backend-preferences-v1.json && echo "selection back as before"'
fi

step "V-5: remove the downloaded runtime"
if [ -n "$V3" ] && yesno "Remove the runtime downloaded in V-3?"; then
    ask "Type it exactly as 'runtime ls' lists it (name@version)"; RM=$ANSWER
    run "\$LMS runtime remove '$RM' 2>&1"
    run '$LMS runtime ls 2>&1'
    run 'diff "$RES/bp-before.json" $I/backend-preferences-v1.json && echo "selection unchanged"'
fi

step "V-6: a restart keeps LM Link and the server settings"
if yesno "Quit LM Studio from IgorLM's dashboard now and check what survives the restart?"; then
    run '$LMS link status 2>&1 | head -5'
    run 'python3 -m json.tool $I/http-server-config.json 2>&1 > "$RES/hsc-before.json"; cat "$RES/hsc-before.json"'
    pause "On the dashboard: Home → App Control → Quit LM Studio. Then make one IgorLM call (any digest) so IgorLM starts LM Studio again."
    run '$LMS link status 2>&1 | head -5'
    run 'ss -ltn | grep ":1234 "'
    run 'python3 -m json.tool $I/http-server-config.json 2>&1 | diff "$RES/hsc-before.json" - && echo "server settings unchanged"'
fi

step "summary"
echo "Done. Paste this terminal output to Claude (the full log: $LOG)."
