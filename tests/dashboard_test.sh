#!/usr/bin/env bash
# The dashboard test on the laptop, in one run: the tray is gone, the app-grid launcher opens the
# dashboard, and every Home / Performance / App Control control does what it says. Where a check
# needs your eyes it asks you; everything else it checks itself (IgorLM's API, systemctl, lms,
# nvidia-smi) and logs it.
#
#   bin/igorlmctl update          first: pulls integration/pilot, re-runs the installer, restarts
#   tests/dashboard_test.sh       then this; it logs to spike-results/dashboard-<time>.log
#
# It never runs on the machine that serves LM Studio to others (the lmstudio-loopback.socket unit).
# It changes only what you change on the page, and puts back the history scan cadence and the
# start-at-login switch at the end. It quits LM Studio and stops IgorLM only when you click the
# buttons that do that, and starts IgorLM again afterwards.
set -u
if systemctl --user cat lmstudio-loopback.socket >/dev/null 2>&1; then
    echo "Refusing: this machine serves LM Studio to others (lmstudio-loopback.socket). Laptop only."; exit 2
fi
REPO="$(cd "$(dirname "$0")/.." && pwd)"
M="$REPO/bin/igorlmctl"
DASH="http://127.0.0.1:1236"
RES="$REPO/spike-results"
mkdir -p "$RES"
LOG="$RES/dashboard-$(date +%Y%m%d-%H%M%S).log"
exec > >(trap '' INT; exec tee -a "$LOG") 2>&1

say()   { printf '\n%s\n' "$*"; }
note()  { printf '\n[NOTE] %s\n' "$*"; }
ok()    { printf '[OK] %s\n' "$*"; }
bad()   { printf '[PROBLEM] %s\n' "$*"; PROBLEMS=$((PROBLEMS + 1)); }
run()   { printf '\n$ %s\n' "$1"; eval "$1" </dev/null; local rc=$?; printf '[rc=%s]\n' "$rc"; return "$rc"; }
pause() { printf '\n>>> YOUR TURN: %s\n' "$*"; read -r -p '    press Enter when done ' _ </dev/tty; printf '[done] %s\n' "$(date +%T)"; }
ask()   { local a=; printf '\n>>> %s\n' "$1"; read -r -p '    answer: ' a </dev/tty; printf '[ANSWER] %s => %s\n' "$1" "$a"; ANSWER=$a; }
yesno() { local a=; printf '\n>>> %s [y/N] ' "$1"; read -r a </dev/tty; printf '[ANSWER] %s => %s\n' "$1" "${a:-n}"; [[ $a == [yY]* ]]; }
step()  { printf '\n════════ %s ════════  (%s)\n' "$1" "$(date +%T)"; }
PROBLEMS=0

# One field of a dashboard GET, by a dotted path (home: "routing.mode"); empty when absent.
get() {   # $1 route, $2 dotted path
    curl -s -m 5 "$DASH$1" | python3 -c 'import json,sys
try: d = json.load(sys.stdin)
except Exception: print(""); sys.exit(0)
for k in sys.argv[1].split("."):
    d = d.get(k) if isinstance(d, dict) else None
print("" if d is None else (json.dumps(d) if isinstance(d, (dict, list)) else d))' "$2"
}
up()        { [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' "$DASH/settings/api/home")" = 200 ]; }
wait_up()   { local i; for i in $(seq 1 "${1:-60}"); do up && return 0; sleep 1; done; return 1; }
wait_down() { local i; for i in $(seq 1 "${1:-30}"); do up || return 0; sleep 1; done; return 1; }
units()     { systemctl --user is-active igorlm igorlm-balancer 2>&1 | tr '\n' ' '; }
local_models() { lms ps --json 2>/dev/null </dev/null | python3 -c 'import json,sys
try: rows = json.load(sys.stdin)
except Exception: rows = []
print(" ".join(r.get("identifier", "?") for r in rows if not r.get("deviceIdentifier")))'; }
peer_models() { lms ps --json 2>/dev/null </dev/null | python3 -c 'import json,sys
try: rows = json.load(sys.stdin)
except Exception: rows = []
print(" ".join(r.get("identifier", "?") for r in rows if r.get("deviceIdentifier")))'; }
gpu_used()  { nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1; }
lms_app()   { pgrep -u "$(id -u)" -f '/LM-Studio/lm-studio|lm-studio --' >/dev/null; }
own_vision(){ pgrep -u "$(id -u)" -af 'llama-server.*--port 1237' || true; }   # IgorLM's own engine only (port 1237), not LM Studio's

say "IgorLM dashboard test. Log: $LOG"
CADENCE0= ; AUTOSTART0=
restore() {   # put back what this test may have changed, also on Ctrl-C
    trap '' INT PIPE
    if up; then
        [ -n "$CADENCE0" ] && [ "$(get /settings/api/history-scan cadence)" != "$CADENCE0" ] \
            && note "the history scan cadence is '$(get /settings/api/history-scan cadence)'; it was '$CADENCE0': set it back on Home"
        [ -n "$AUTOSTART0" ] && [ "$(get /settings/api/home autostart.enabled)" != "$AUTOSTART0" ] \
            && note "Start at login is '$(get /settings/api/home autostart.enabled)'; it was '$AUTOSTART0': set it back on Home"
    else
        note "IgorLM is not answering: start it with  $M open"
    fi
}
trap restore EXIT
trap 'exit 130' INT TERM

step "1: the code and the install"
run 'git -C "$REPO" log --oneline -1'
run 'git -C "$REPO" status -sb | head -3'
[ "$(git -C "$REPO" rev-parse HEAD)" = "$(git -C "$REPO" rev-parse '@{u}' 2>/dev/null)" ] \
    && ok "the checkout is current with its upstream" \
    || bad "the checkout is not current with its upstream: run  $M update  first"
run 'ls ~/.config/autostart/ 2>/dev/null'
[ -e ~/.config/autostart/igorlm-tray.desktop ] && bad "the old tray autostart entry is still there" || ok "no tray autostart entry"
pgrep -u "$(id -u)" -f 'igorlm/tray.py' >/dev/null && bad "an old tray process still runs" || ok "no tray process"
run 'grep -E "^(Name|Exec)=" ~/.local/share/applications/igorlm.desktop'
grep -q 'igorlmctl open' ~/.local/share/applications/igorlm.desktop 2>/dev/null \
    && ok "the app-grid entry runs igorlmctl open" || bad "the app-grid entry does not run 'igorlmctl open' (try: $M launcher)"
run 'units'
wait_up 30 && ok "IgorLM answers on $DASH" || bad "IgorLM does not answer on $DASH"
run '"$M" doctor | grep -E "^(vision|chat|balancer|lm studio)"'
if "$M" doctor 2>/dev/null | grep -qE '^vision +: READY'; then ok "vision is READY (doctor ran its image check)"; else bad "vision is not READY: see doctor's vision line above"; fi

step "2: the app-grid launcher"
pause "Open IgorLM from the app grid (Activities, type IgorLM, click it)."
yesno "Did the dashboard open in your browser, on the Home tab, within a few seconds?" && ok "the launcher opened Home" || bad "the launcher did not open Home"
run 'curl -s -o /dev/null -w "%{http_code}\n" "$DASH/dashboard"'

step "3: Home"
run 'get /settings/api/home engines.line; get /settings/api/home setup.text; get /settings/api/home routing.mode'
yesno "Does Home show: IgorLM running, the engines line, a setup line like 'N of M checks ok', the routing mode and today's / all-time savings?" \
    && ok "Home shows its cards" || bad "Home is missing something (see the answer)"
MODE0=$(get /settings/api/home routing.mode)
if [ -z "$MODE0" ]; then
    note "a saved model list decides routing on this machine, so Home has no mode buttons: the mode check is skipped"
    yesno "Does Home's Routing card say a model list is saved and link to the Models tab?" && ok "the Routing card explains the saved list" || bad "the Routing card does not explain the saved list"
else
    pause "On Home, change the routing mode to a different one (now: $MODE0)."
    MODE1=$(get /settings/api/home routing.mode)
    run '"$M" status | grep -iE "mode|models"'
    [ -n "$MODE1" ] && [ "$MODE1" != "$MODE0" ] && ok "the mode changed: $MODE0 -> $MODE1" || bad "the mode did not change (still '$MODE1')"
    pause "Change the routing mode back to $MODE0."
    [ "$(get /settings/api/home routing.mode)" = "$MODE0" ] && ok "the mode is back to $MODE0" || bad "the mode is not back to $MODE0"
fi

step "3b: the new look and the detail views"
yesno "Does the dashboard have the new look: colored card edges, a sticky summary bar with small gauges at the top, an engine load bar per engine, a setup ring and a savings sparkline?" \
    && ok "the new look shows" || bad "the new look is missing or broken (see the answer)"
pause "Click 'Details ›' on Engines, then Back. Then Savings (bar chart per day), then press Esc. Then History scan, then IgorLM. Use Back, Esc and the browser's back button at least once each."
yesno "Did each Details view open, show its chart or table, and did Back, Esc and the browser's back button each return to the cards?" \
    && ok "the detail views work" || bad "a detail view misbehaved (see the answer)"
yesno "Is anything hard to read (contrast, overlapping text, a chart with no numbers)? (y = yes, something is hard to read)" \
    && bad "something is hard to read (see the next answer)" || ok "everything readable"

step "3c: Check for updates"
F0=$(get /settings/api/update fetched_at)
pause "In the IgorLM card, click 'Check for updates'."
sleep 2
F1=$(get /settings/api/update fetched_at)
run 'get /settings/api/update fetch_note; get /settings/api/update pending'
[ -n "$F1" ] && [ "$F1" != "$F0" ] && ok "a fetch ran (fetched_at moved)" || bad "fetched_at did not move: $F0 -> $F1"
yesno "Did the card show 'as of <time>', no password or key prompt appear, and no error?" && ok "Check for updates worked" || bad "Check for updates misbehaved"
if [ "$(get /settings/api/home freshness.behind)" -gt 0 ] 2>/dev/null; then
    note "updates are available: the Update button is tested below, at the end"
    UPDATE_PENDING=1
else
    note "IgorLM is current: the Update button is tested with the next push (the Performance cards)"
fi

step "4: the history scan card"
CADENCE0=$(get /settings/api/history-scan cadence)
run 'get /settings/api/history-scan label; get /settings/api/history-scan last_scan'
pause "In the History scan card, set the frequency to every 8 hours, then reload the page (F5)."
[ "$(get /settings/api/history-scan cadence)" = 8 ] && ok "the cadence is 8 h" || bad "the cadence is '$(get /settings/api/history-scan cadence)', not 8"
yesno "After the reload, does the card still say every 8 hours?" && ok "it stuck" || bad "it did not stick on the page"
pause "Set it to Off."
[ "$(get /settings/api/history-scan cadence)" = off ] && ok "the cadence is off" || bad "the cadence is not off"
yesno "Do Home AND the Performance tab now warn that history older than Claude Code's retention is lost?" && ok "the Off warning shows" || bad "the Off warning is missing"
pause "Set it back to every $CADENCE0 hours (it was '$CADENCE0')."
[ "$(get /settings/api/history-scan cadence)" = "$CADENCE0" ] && ok "the cadence is back" || bad "the cadence is not back to $CADENCE0"

step "5: Start at login"
AUTOSTART0=$(get /settings/api/home autostart.enabled)
run 'systemctl --user is-enabled igorlm igorlm-balancer'
pause "On Home, turn Start at login OFF."
run 'systemctl --user is-enabled igorlm igorlm-balancer'
[ "$(systemctl --user is-enabled igorlm 2>/dev/null)" = disabled ] && ok "the unit is disabled" || bad "the unit is not disabled"
up && ok "IgorLM kept running" || bad "IgorLM stopped when the switch was turned off"
pause "Turn Start at login back ON."
[ "$(systemctl --user is-enabled igorlm 2>/dev/null)" = enabled ] && ok "the unit is enabled again" || bad "the unit is not enabled"

step "6: Performance"
BUILT0=$(get /settings/api/performance report.built_at)
run 'get /settings/api/performance report.text'
pause "Open the Performance tab and click Refresh. While it builds, click Refresh once more. Then press Enter (the script waits for the build itself)."
for i in $(seq 1 120); do [ "$(get /settings/api/performance job.state)" = running ] || break; sleep 5; done
BUILT1=$(get /settings/api/performance report.built_at)
run 'get /settings/api/performance job'
[ -n "$BUILT1" ] && [ "$BUILT1" != "$BUILT0" ] && ok "a new report was built ($BUILT0 -> $BUILT1)" || bad "no new report (built_at still '$BUILT1')"
yesno "Did you see progress while it built, the old report stayed until the new one came, and the second click did NOT start a second build?" \
    && ok "Refresh behaved" || bad "Refresh misbehaved (see the answer)"

step "7: Restart"
BOOT0=$(get /settings/api/home boot_id)
pause "On Home, click Restart and confirm."
wait_down 20 >/dev/null; wait_up 90 && ok "IgorLM answers again" || bad "IgorLM did not come back within 90 s"
[ "$(get /settings/api/home boot_id)" != "$BOOT0" ] && ok "it is a new daemon" || bad "the boot id did not change"
yesno "Did the page reconnect by itself (no manual reload)?" && ok "the page reconnected" || bad "the page did not reconnect"

step "8: App Control: Unload models"
LOCAL0=$(local_models); PEER0=$(peer_models); GPU0=$(gpu_used)
say "Loaded on this laptop: ${LOCAL0:-nothing}. Over LM Link: ${PEER0:-nothing}. GPU used: $GPU0. IgorLM's own vision engine: $(own_vision | wc -l) process(es)."
pause "In the App Control card, click Unload models and confirm. Read the answer."
ask "What did the answer say? (copy it)"
LOCAL1=$(local_models)
[ -z "$LOCAL1" ] && ok "no local model is loaded" || bad "still loaded locally: $LOCAL1"
[ "$(peer_models)" = "$PEER0" ] && ok "the LM Link models are untouched" || bad "the LM Link list changed: '$PEER0' -> '$(peer_models)'"
run 'own_vision'
say "GPU used now: $(gpu_used) (was $GPU0)"
pause "In a Claude Code session, ask: Use mcp__igorlm__digest to summarise README.md in this repo"
yesno "Did the digest work?" && ok "a call after Unload worked" || bad "the call after Unload failed"
run 'local_models'

step "9: App Control: Quit LM Studio"
note "close or idle every other Claude Code session first: any IgorLM call starts LM Studio again at once (free until needed), which would hide what Quit did"
GPU0=$(gpu_used)
lms_app && ok "LM Studio's app runs" || note "LM Studio's app is not running now"
pause "Click Quit LM Studio and confirm. Wait for its answer, then press Enter AT ONCE (the checks below must run before anything restarts LM Studio)."
sleep 3
lms_app && bad "LM Studio's app still runs" || ok "LM Studio's app is gone"
run 'pgrep -u "$(id -u)" -af "lm-studio" | cut -c1-120'
say "GPU used now: $(gpu_used) (was $GPU0)"
G0=${GPU0%% *}; G1=$(gpu_used); G1=${G1%% *}
if [[ $G0 =~ ^[0-9]+$ && $G1 =~ ^[0-9]+$ ]]; then
    [ $((G0 - G1)) -ge 4000 ] && ok "Quit freed the GPU: $G0 -> $G1 MiB" || bad "Quit did not free the GPU: $G0 -> $G1 MiB"
fi
run 'pgrep -u "$(id -u)" -af "extensions/backends/.*llama-server" | grep -v -- "--port 1237" | cut -c1-120'
ask "What did Quit's answer say? (copy it: it should name the GPU memory before and after)"
[[ $ANSWER == *"MiB before"*"MiB after"* ]] && ok "Quit reports the GPU memory" || bad "Quit's answer has no GPU figures"
pause "In Claude Code, run the same digest again (IgorLM should start LM Studio by itself)."
yesno "Did it work?" && ok "IgorLM brought LM Studio back" || bad "the call after Quit failed"
yesno "Did LM Studio open without a 'crashed' / 'did not shut down correctly' message?" && ok "a clean quit" || bad "LM Studio reported an unclean exit"

step "10: App Control: Stop IgorLM"
pause "Click Stop IgorLM and confirm."
wait_down 20 && ok "IgorLM stopped answering" || bad "IgorLM still answers"
for i in $(seq 1 15); do [ "$(systemctl --user is-active igorlm 2>/dev/null)" != active ] && [ "$(systemctl --user is-active igorlm-balancer 2>/dev/null)" != active ] && break; sleep 1; done
run 'units'
if [ "$(systemctl --user is-active igorlm 2>/dev/null)" != active ] && [ "$(systemctl --user is-active igorlm-balancer 2>/dev/null)" != active ]; then
    ok "both units are down: $(units)"; else bad "a unit is still active: $(units)"; fi
run 'own_vision'
yesno "Does the page say 'IgorLM is stopped. Open IgorLM from the app grid to start it again.' and has stopped updating?" \
    && ok "the stopped page" || bad "the stopped page is wrong"
pause "Open IgorLM from the app grid again."
wait_up 90 && ok "the launcher started IgorLM again" || bad "IgorLM did not start from the app grid"

step "11: App Control: Stop everything"
pause "On the newly opened dashboard, click Stop everything and confirm."
GPU0=$(gpu_used)
wait_down 30 && ok "IgorLM stopped" || bad "IgorLM still answers"
for i in $(seq 1 15); do [ "$(systemctl --user is-active igorlm 2>/dev/null)" != active ] && [ "$(systemctl --user is-active igorlm-balancer 2>/dev/null)" != active ] && break; sleep 1; done
if [ "$(systemctl --user is-active igorlm 2>/dev/null)" != active ] && [ "$(systemctl --user is-active igorlm-balancer 2>/dev/null)" != active ]; then
    ok "both units are down: $(units)"; else bad "a unit is still active: $(units)"; fi
sleep 3
lms_app && bad "LM Studio's app still runs" || ok "LM Studio's app is gone too"
run 'pgrep -u "$(id -u)" -af "lm-studio" | cut -c1-120'
say "GPU used now: $(gpu_used) (was $GPU0). With LM Studio quit and nothing restarting it, this should be near zero."
pause "Open IgorLM from the app grid again (it starts IgorLM; LM Studio comes back on the next call)."
wait_up 90 && ok "IgorLM is back" || bad "IgorLM did not come back"

step "12: Claude Code"
pause "In a NEW Claude Code session ask, one at a time:
      1. Run mcp__igorlm__doctor
      2. Use mcp__igorlm__describe_image on any screenshot in ~/Pictures
      3. Use mcp__igorlm__run_and_digest to run 'ls -la' and tell me the biggest file"
yesno "Did all three work?" && ok "Claude Code works" || bad "a Claude Code call failed"

if [ "${UPDATE_PENDING:-0}" = 1 ]; then
    step "13: Update IgorLM"
    C0=$(get /settings/api/home daemon.commit)
    pause "In the IgorLM card, click 'Update IgorLM', read the list of changes in the dialog, confirm, and watch it run until the page reconnects."
    wait_up 300 && ok "IgorLM answers after the update" || bad "IgorLM did not come back within 5 min"
    run 'get /settings/api/update state; get /settings/api/update log_tail | tail -5'
    [ "$(get /settings/api/update state)" = done ] && ok "the update reports done" || bad "the update state is '$(get /settings/api/update state)'"
    [ "$(get /settings/api/home daemon.commit)" != "$C0" ] && ok "IgorLM runs the new commit" || bad "IgorLM still runs $C0"
    run 'git -C "$REPO" log --oneline -1'
fi

step "results"
say "Problems found: $PROBLEMS. The log: $LOG"
ask "Anything else that looked wrong, confusing or ugly? (Enter for nothing)"
say "Done. Paste this terminal output (or the log at $LOG) to Claude."
