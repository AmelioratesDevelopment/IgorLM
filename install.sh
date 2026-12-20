#!/bin/bash
#
# install.sh — set up IgorLM (local-LLM offload for Claude Code) from THIS checkout, or from
# an IgorLM release.
#
#   ./install.sh            do everything (idempotent — safe to re-run)
#   ./install.sh --check    report what is present / missing, change nothing
#
# From a downloaded release (unzip igorlm-<version>.zip, cd into the folder, ./install.sh):
# the folder is ADOPTED first (python3 -m igorlm.release adopt: copied into
# ~/.local/share/igorlm/app/versions/<version> with its own venv built from requirements.lock,
# and ~/.local/share/igorlm/app/current pointed at it), then <app>/current/install.sh runs with
# the same flags. Every registration of a release install names <app>/current, never a version
# directory, so an update switches `current` and changes no registration (feature_release_updates
# FR-12, FR-14). IGORLM_APP_DIR moves the app directory. Nothing here asks for root.
#
# Flags:
#   --check          dry run: print what WOULD happen, touch nothing
#   --skip-models    do not download LM Studio models (the chat model is large)
#   --no-hook        do not register the Read/Bash/clew gates or the subagent briefing hook
#   --no-doctrine    do not append the IgorLM doctrine to ~/.claude/CLAUDE.md
#   --force          overwrite an igorlm.service / desktop entry / igorlmctl symlink
#                    that already exists and points at a DIFFERENT checkout (step 3/6/7/8/8b).
#                    A stale igorlmctl link (into an IgorLM tree that is gone, or that no
#                    install pointer and no igorlm unit claims) is replaced without it
#   --no-report-timer  do not install the report refresh timer (step 8b)
#   --plugin         wire Claude Code through the IgorLM plugin instead of settings.json and
#                    CLAUDE.md: steps 10-11 retire this checkout's hooks and the managed
#                    doctrine block (backed up first) and set `claude-integration` to plugin.
#                    Refused, with nothing changed, beside an unmarked or duplicate doctrine.
#                    Once the mode is plugin every later run (and `igorlmctl update`) keeps
#                    it; `igorlmctl integration settings` goes back. --no-hook and
#                    --no-doctrine do not apply in plugin mode
#   --claude-only    run only the Claude Code steps (1, 8c, 9-11); the systemd session is
#                    then not a hard prerequisite
#   --refresh        re-register what names this tree, and nothing else (the release updater
#                    runs <app>/current/install.sh --refresh after switching versions): unit
#                    files rewritten + daemon-reload (no enable, no start, no restart), the
#                    igorlmctl link, the desktop entry, the report timer, the install pointer
#                    and the hooks. The venv must already work (it is never built here); LM
#                    Studio, the engine config and the MCP registration are skipped; the
#                    doctrine is only refreshed when its managed block is stale, never appended.
#                    Hooks are refreshed when the claude CLI is on PATH or ~/.claude/settings.json
#                    exists. With --force it takes over another root's registrations (a migration)
#   --settings       go back to settings.json wiring: steps 10-11 write this checkout's hooks
#                    and the doctrine block as usual, then the mode becomes settings, only
#                    once both are back (`igorlmctl integration settings` runs
#                    ./install.sh --claude-only --settings). Earlier --no-hook/--no-doctrine
#                    choices are not remembered: both come back. If only some come back the
#                    mode stays plugin (the ✗ lines say why) and the next run retires them
#
# Environment:
#   IGORLM_REPORT_TIMER=auto|on|off   the report refresh timer (step 8b): auto (default)
#                    installs it on a HEADLESS host only (`igorlmctl headless`: an ssh
#                    session, or no display), on installs it anywhere, off never. A timer
#                    you masked (systemctl --user mask igorlm-report.timer) is left alone.
#   IGORLM_SKIP_SERVICES=1   write files but make no systemctl call in step 8b, and stop no
#                    legacy tray in step 8a (tests)
#   IGORLM_SKIP_SETUP_SUMMARY=1   do not print the closing LM Studio setup summary (tests:
#                    the summary reads this machine's LM Studio, which a test must not)
#   IGORLM_CHAT_MODEL, IGORLM_CHAT_CTX   the chat model steps 4-5 download, load and name in
#                    the first backends.toml (default: the catalog's approved entry for this
#                    machine's card; with no card read, qwen3.6-35b-a3b at 172032). Setting
#                    IGORLM_CHAT_MODEL or IGORLM_CHAT_GET reads no card and keeps context
#                    172032 unless IGORLM_CHAT_CTX is given
#   IGORLM_NVIDIA_SMI=PATH   the nvidia-smi step 4 reads the card with (default: nvidia-smi on
#                    PATH; read-only `--query-gpu=name,memory.total`)
#   IGORLM_INSTALL_LMSTUDIO=URL   the LM Studio base URL steps 4-5 talk to (default
#                    http://127.0.0.1:1234; tests point it at their own server)
#   IGORLM_BALANCER_PYTHON=PATH   the interpreter step 1 checks for the balancer unit (default
#                    /usr/bin/python3, the one igorlm-balancer.service runs; tests only — the
#                    unit itself always names /usr/bin/python3)
#   IGORLM_INSTALL_STOP_AFTER=5   end the run after step 5 (tests only: steps 6-7 enable and
#                    restart the REAL user units whatever HOME says)
#
# Touches, outside this repo (all user-scope, no root):
#   REPO/.venv                                        Python env (uv or venv+pip)
#   ~/.local/bin/igorlmctl                             symlink -> REPO/bin/igorlmctl
#                                                       (a stale IgorLM link is replaced)
#   ~/.config/igorlm/backends.toml                     engine config (written once — an
#                                                       existing file is NEVER overwritten)
#   ~/.config/systemd/user/igorlm-balancer.service, igorlm.service
#   ~/.config/systemd/user/igorlm-report.service, igorlm-report.timer   (headless hosts)
#   ~/.config/autostart/igorlm-tray.desktop   REMOVED when it starts an IgorLM legacy tray
#                                                       (step 8a; this user's legacy trays stop)
#   ~/.local/share/applications/igorlm.desktop
#   ~/.claude/settings.json   (hooks.PreToolUse -> igorlm/gates/{read_gate.sh,bash_gate.py,
#                                                 clew_gate.py},
#                              hooks.SubagentStart -> igorlm/gates/subagent_brief.py)
#   ~/.claude/CLAUDE.md       (appends docs/claude-instructions.md between marker comments;
#                              refuses to append beside an unmarked hand-pasted copy)
#   Claude Code MCP registration (user scope, http://127.0.0.1:1236/mcp)
#   ~/.local/state/igorlm/install.json   the install pointer: where this checkout is, for
#                              the IgorLM Claude Code plugin (step 8c, every real run)
#   ~/.local/state/igorlm/claude-integration   the wiring mode, settings | plugin (--plugin)
#
# In plugin mode steps 10-11 REMOVE this checkout's hooks from settings.json and the managed
# block from CLAUDE.md instead of writing them: the plugin (claude-plugin/) provides both.
# This checkout must not live under ~/.claude/plugins/ (a marketplace clone is replaced on every
# plugin update, taking .venv and the units' code with it); install.sh refuses to run there.
#
# Requires Python >= 3.11 (igorlm/backends.py reads backends.toml with the stdlib
# `tomllib`, added in 3.11 — there is no TOML writer in the stdlib at any version, which
# is why the engine config is emitted from a hand-rolled template, not a library), both as
# python3 on PATH and as /usr/bin/python3, which igorlm-balancer.service runs.
#
set -uo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
REPO=$HERE
# layout_ask ARGS — igorlm/release/layout.py, the ONE place that decides the install kind and
# the root registrations name (feature_release_updates FR-11, FR-12), on the system python3.
layout_ask() { (cd "$HERE" && python3 -m igorlm.release.layout "$@"); }
# A checkout is its own root, as always. A release tree (RELEASE.json) asks: <app>/current when
# this tree is the current version (readlink -f above went THROUGH current, so it must not be the
# answer), else this tree itself (a download to adopt).
KIND=git
if [ -f "$HERE/RELEASE.json" ]; then
    KIND=$(layout_ask kind "$HERE" 2>/dev/null) || { echo "refusing to install: $(layout_ask kind "$HERE" 2>&1)"; exit 1; }
    if [ "$KIND" = release ]; then
        REPO=$(layout_ask stable-root "$HERE") || { echo "cannot tell where this release is installed (python3 -m igorlm.release.layout failed): install Python >= 3.11 and re-run"; exit 1; }
    fi
fi
CHECK=0; SKIP_MODELS=0; NO_HOOK=0; NO_DOCTRINE=0; FORCE=0; NO_REPORT_TIMER=0
PLUGIN=0; CLAUDE_ONLY=0; SETTINGS_WIRING=0; REFRESH=0
for a in "$@"; do case "$a" in
    --check) CHECK=1 ;; --skip-models) SKIP_MODELS=1 ;; --refresh) REFRESH=1 ;;
    --no-hook) NO_HOOK=1 ;; --no-doctrine) NO_DOCTRINE=1 ;; --force) FORCE=1 ;;
    --no-report-timer) NO_REPORT_TIMER=1 ;;
    --plugin) PLUGIN=1 ;; --claude-only) CLAUDE_ONLY=1 ;; --settings) SETTINGS_WIRING=1 ;;
    # The whole header comment: it ends at the first line that is not a comment.
    -h|--help) sed -n '2,/^[^#]/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown flag: $a"; exit 1 ;;
esac; done
[ "$PLUGIN$SETTINGS_WIRING" = 11 ] && { echo "--plugin and --settings ask for opposite wirings: pick one"; exit 1; }
[ "$REFRESH" = 1 ] && [ "$PLUGIN$SETTINGS_WIRING$CLAUDE_ONLY" != 000 ] && { echo "--refresh re-registers the current wiring: it takes no --plugin, --settings or --claude-only"; exit 1; }
# FR-11 (feature_claude_code_plugin): never from Claude Code's plugin directory. A marketplace
# clone there is replaced on every plugin update, which would wipe .venv and leave the systemd
# units pointing at code that is gone. Checked before anything else, --check included. Both
# sides resolved: ~/.claude itself is often a link into a dotfiles checkout.
case "$REPO/" in
    "$(readlink -m "$HOME/.claude/plugins")/"*|"$(readlink -f "$HOME")/.claude/plugins/"*)
        echo "refusing to install from $REPO: it is inside ~/.claude/plugins/, which Claude Code replaces on every plugin update."
        echo "clone IgorLM to a stable path (for example: git clone <repo> ~/IgorLM), run ./install.sh --plugin there, and add that clone as the plugin marketplace."
        exit 1 ;;
esac
# A release tree that is not <app>/current: a downloaded release, adopted first (FR-14), or an
# installed version that is not the current one, which is never installed from.
if [ "$KIND" = release ] && [ "$REPO" = "$HERE" ]; then
    APP=$(layout_ask app-root) || { echo "cannot find the IgorLM app directory (is IGORLM_APP_DIR an absolute path?)"; exit 1; }
    case "$HERE/" in
        "$(readlink -m "$APP")/"*)
            echo "refusing to install from $HERE: it is an installed IgorLM version, but not the current version ($APP/current). Run igorlmctl update or igorlmctl rollback instead."
            exit 1 ;;
    esac
    # A host that already runs IgorLM from elsewhere (a git checkout) moves with
    # `igorlmctl migrate --to-release`, which retires that install's hooks; adopting beside it
    # would run every gate twice. The pointer names that install while its tree exists.
    OTHER=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("root") or "")' "$HOME/.local/state/igorlm/install.json" 2>/dev/null) || OTHER=""
    if [ -n "$OTHER" ] && [ -d "$OTHER" ] && [ "$OTHER" != "$APP/current" ] && [ "$OTHER" != "$(readlink -m "$APP")/current" ]; then
        echo "refusing to install from $HERE: this host already runs IgorLM from $OTHER. Move it with: igorlmctl migrate --to-release (it installs the channel's release and retires $OTHER's registrations)"
        exit 1
    fi
    ADOPT_VERSION=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["version"])' "$HERE/RELEASE.json" 2>/dev/null) || ADOPT_VERSION="<version>"
    if [ "$CHECK" = 1 ]; then
        echo "[check] would adopt $HERE into $APP/versions/$ADOPT_VERSION (copy it, build its venv from requirements.lock, point $APP/current at it), then run $APP/current/install.sh $*"
        echo "[check] the dry run below is from this folder; after adoption every path names $APP/current"
    elif [ "$REFRESH" = 1 ]; then
        echo "--refresh re-registers an installed release; this folder is not installed yet: run ./install.sh"; exit 1
    else
        echo "── IgorLM first install: adopting $HERE into $APP ──"
        (cd "$HERE" && python3 -m igorlm.release adopt "$HERE") || { echo "install FAILED — $HERE was not adopted (see above); nothing is registered"; exit 1; }
        exec "$APP/current/install.sh" "$@"
    fi
fi
# link_target PATH — what a link we wrote names: the link's own text on a release install (it
# must name <app>/current itself, not the version behind it), the fully resolved path on a
# checkout (as always).
link_target() { if [ "$KIND" = release ]; then readlink "$1"; else readlink -f "$1"; fi; }

# The doctrine's markers + classification (step 11), shared with `igorlmctl update`, and the
# settings.json hook edits (step 10), shared with `igorlmctl uninstall`, and the report
# refresh timer step (8b), and the legacy tray's retirement (8a), and the igorlmctl link
# rules (step 3), shared with `igorlmctl uninstall`.
for lib in doctrine hooks report_timer legacy_tray ctl_link; do
    # shellcheck source=lib/doctrine.sh source=lib/hooks.sh source=lib/report_timer.sh source=lib/legacy_tray.sh source=lib/ctl_link.sh
    . "$REPO/lib/$lib.sh" || { echo "incomplete checkout: $REPO/lib/$lib.sh is missing — re-clone or git -C $REPO checkout -- lib"; exit 1; }
done

LMS=${IGORLM_LMS:-$HOME/.lmstudio/bin/lms}
CHAT_MODEL=${IGORLM_CHAT_MODEL:-qwen3.6-35b-a3b}
CHAT_GET=${IGORLM_CHAT_GET:-https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF@iq3_xxs}
CHAT_CTX=${IGORLM_CHAT_CTX:-172032}
CHAT_PARALLEL=${IGORLM_CHAT_PARALLEL:-1}
# Step 4's `lms ls` fact for the chat model, handed to step 5 (FR-13): yes | no | unknown.
CHAT_LOCAL_COPY=unknown
LMSTUDIO_URL=${IGORLM_INSTALL_LMSTUDIO:-http://127.0.0.1:1234}
LMSTUDIO_URL=${LMSTUDIO_URL%/}
VISION_MODEL=${IGORLM_VISION_MODEL:-qwen3-vl-4b-instruct}
VISION_GET=${IGORLM_VISION_GET:-https://huggingface.co/lmstudio-community/Qwen3-VL-4B-Instruct-GGUF@q4_k_m}
MISSING=0
WARNINGS=0

ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
todo() { printf '  \033[33m→\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31m✗\033[0m %s\n' "$*"; MISSING=1; }
# collision() is `bad`'s red ✗ without setting MISSING — a pre-existing-install collision
# (steps 3/6/7/8) is refused pending --force, but it is NOT the same condition as a missing hard
# prerequisite (step 1) and must not be reported as one in the closing summary.
collision() { printf '  \033[31m✗\033[0m %s\n' "$*"; WARNINGS=1; }
act()  { [ "$CHECK" = 1 ] && { todo "would: $*"; return 1; }; todo "$*"; return 0; }
up()   { curl -sf --max-time 2 "$1" >/dev/null 2>&1; }

# backup_file <path> — timestamped copy before we rewrite a file we did not create.
# Steps 10 and 11 edit ~/.claude/settings.json and ~/.claude/CLAUDE.md, which belong to
# Claude Code and can be large and irreplaceable (a real one measured 132 KB of settings
# this installer must not be the reason anyone loses). Both edits are additive and both
# stage through a tmp file, so a failure mid-write cannot corrupt the original — but a
# correct-looking edit with an unintended result has no undo, and that is what this is for.
# Copies land under the project's own state dir, never in ~/.claude, and survive
# `igorlmctl uninstall` along with the ledger. Prints the path so it is discoverable.
# Never fatal: a failed backup is reported and the caller decides.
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

# integration ARGS — igorlm/integration.py, the ONE owner of the Claude Code wiring mode
# (settings | plugin), the install pointer and the retire edits (feature_claude_code_plugin).
integration() { (cd "$REPO" && python3 -m igorlm.integration "$@"); }

# plugin_wiring — steps 10-11 in plugin mode: retire this checkout's settings.json hooks and
# the managed CLAUDE.md block (backups first, the mode written last). Sets WIRING to what is
# in force afterwards: plugin when the switch went through (or would, under --check), else
# settings, so the steps below register the settings.json wiring as usual. A refusal (an
# unmarked or duplicate doctrine) is advice, not a failure, as in step 11.
plugin_wiring() {
    local out rc line
    if [ "$CHECK" = 1 ]; then out=$(integration switch plugin --check 2>&1); rc=$?
    else out=$(integration switch plugin 2>&1); rc=$?; fi
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        case "$rc" in
            0) if [ "$CHECK" = 1 ]; then todo "$line"; else ok "$line"; fi ;;
            3) todo "$line" ;;
            *) bad "$line" ;;
        esac
    done <<<"$out"
    # What is in force now: a refusal or a failure keeps the mode it had, and a host that was
    # already in plugin mode must not get its settings.json hooks back (they would run twice).
    if [ "$rc" = 0 ] || [ "$(integration mode 2>/dev/null)" = plugin ]; then WIRING=plugin
    else WIRING=settings; fi
}

# install_desktop_entry <path> <label> <content> — shared by step 8's two entries.
# A desktop entry that already exists and does not reference THIS repo is a collision
# with another checkout's install (the exact hazard --force exists for, see step 7):
# warn, name what it currently points at, and refuse to touch it without --force.
#
# The TRAILING SLASH on "$REPO/" is load-bearing (see also steps 6 and 7). A bare
# "$REPO" is a SUBSTRING test: with REPO=/home/u/IgorLM it matches a foreign entry
# pointing at /home/u/IgorLM-other/..., reports no collision, and overwrites another
# checkout's install without ever demanding --force — the precise incident this guard
# exists to prevent. Every path we ever write here is "$REPO/" + something, so the
# slash never costs a legitimate match.
install_desktop_entry() {
    local path="$1" label="$2" content="$3"
    if [ -f "$path" ] && ! grep -qF -- "$REPO/" "$path"; then
        echo "  ⚠ pre-existing $label — $path does not point into this repo:"
        grep -E '^(Exec|Icon)=' "$path" 2>/dev/null | sed 's/^/      current: /'
        if [ "$FORCE" != 1 ]; then
            collision "$label collision — not overwritten (re-run with --force to replace it)"
            return
        fi
        if [ "$CHECK" = 1 ]; then echo "      --force: would replace it"; else echo "      --force: replacing it"; fi
    fi
    if [ -f "$path" ] && [ "$(cat "$path" 2>/dev/null)" = "$content" ]; then
        ok "$label up to date"
    elif act "write $label ($path)"; then
        mkdir -p "$(dirname "$path")"
        printf '%s\n' "$content" > "$path"
        ok "$label installed"
    fi
}

# write_unit_file <path> <content> <label> — --refresh's steps 6-7: the unit file only (the
# caller starts the units). Sets UNITS_WRITTEN when it wrote one, for the daemon-reload after.
write_unit_file() {
    local path="$1" want="$2" label="$3"
    if [ -f "$path" ] && [ "$(cat "$path" 2>/dev/null)" = "$want" ]; then
        ok "$label up to date"
    elif act "write $path (not started here: --refresh)"; then
        mkdir -p "$(dirname "$path")"
        printf '%s\n' "$want" > "$path" && { ok "$label written"; UNITS_WRITTEN=1; } || bad "could not write $path"
    fi
}

echo "── IgorLM install ($REPO) ────────────────────────────────"
[ "$CHECK" = 1 ] && echo "[check] dry run — nothing below will be written"

echo "[1/11] prerequisites"
PYV=$(python3 -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null || echo "0.0.0")
if python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
    ok "python3 $PYV (>= 3.11 required — igorlm/backends.py needs stdlib tomllib)"
else
    bad "python3 $PYV — IgorLM requires Python >= 3.11 (tomllib is stdlib only from 3.11 on; install a newer python3 and re-run)"
fi
# FR-16 (bug_release_install_fresh_findings): igorlm-balancer.service runs /usr/bin/python3, not
# the python3 on PATH, and crash-loops on `import tomllib` below 3.11 (Ubuntu 22.04's is 3.10,
# even when a newer python3 comes first on PATH). Not needed for --claude-only (no balancer).
if [ "$CLAUDE_ONLY" != 1 ]; then
    BAL_PY=${IGORLM_BALANCER_PYTHON:-/usr/bin/python3}
    BAL_PYV=$("$BAL_PY" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null) || BAL_PYV=""
    if [ -z "$BAL_PYV" ]; then
        bad "$BAL_PY not found or not runnable — igorlm-balancer.service's interpreter must be Python >= 3.11 (install python3 3.11 or newer as $BAL_PY and re-run)"
    elif "$BAL_PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
        ok "$BAL_PY $BAL_PYV (igorlm-balancer.service's interpreter, >= 3.11)"
    else
        bad "$BAL_PY $BAL_PYV — igorlm-balancer.service's interpreter must be Python >= 3.11 (it imports the stdlib tomllib); a newer python3 first on PATH does not help the service. Upgrade the system python3 (Ubuntu 24.04 ships 3.12) and re-run"
    fi
fi
command -v jq >/dev/null && ok "jq" || bad "jq (apt install jq) — this installer needs it (it reads LM Studio's model lists with it)"
if command -v systemctl >/dev/null && systemctl --user status >/dev/null 2>&1; then ok "systemd user session"
elif [ "$CLAUDE_ONLY" = 1 ]; then todo "no systemd --user session (not needed for --claude-only)"
elif [ "$REFRESH" = 1 ]; then todo "no systemd --user session: --refresh writes the unit files only"
else bad "systemd --user session (log in graphically, or: loginctl enable-linger \$USER)"; fi
if command -v claude >/dev/null; then
    HAVE_CLAUDE=1; ok "claude CLI"
elif [ "$REFRESH" = 1 ] && [ -f "$HOME/.claude/settings.json" ]; then
    # A refresh runs from the updater, whose PATH may not hold the claude CLI; the settings file
    # says Claude Code is used here, and its hooks must keep naming this tree.
    HAVE_CLAUDE=1; ok "Claude Code settings present ($HOME/.claude/settings.json)"
else
    # SOFT on purpose. The daemon serves ANY MCP client over http://127.0.0.1:1236/mcp;
    # registering it with Claude Code, installing the gate hooks and appending the
    # doctrine are all client-side conveniences that only make sense where Claude Code
    # actually runs. Making this hard blocked `igorlmctl update` on the headless engine
    # host entirely (found 2026-09-21) — steps 9-11 now skip instead.
    HAVE_CLAUDE=0; todo "no claude CLI: skipping MCP registration, gate hooks and doctrine (steps 9-11) — the daemon still serves any MCP client on :1236"
fi
command -v uv >/dev/null && ok "uv" || todo "no uv: falling back to python3 -m venv + pip"
command -v nvidia-smi >/dev/null && ok "nvidia-smi (GPU-aware placement)" || todo "no nvidia-smi: vision runs on CPU"
# A DRY RUN REPORTS; it never exits early. jq is absent by default on Ubuntu, so
# bailing here made `./install.sh --check` — the first command in the README, which
# README.md promises always exits 0 — print one ✗ and quit before the other ten steps
# it exists to report on. A real run still refuses to proceed.
if [ "$MISSING" = 1 ]; then
    if [ "$CHECK" = 1 ]; then
        todo "check: continuing anyway — later steps may report less than they would with these installed"
    else
        echo "missing hard prerequisites — install them and re-run"; exit 1
    fi
fi

# --claude-only (igorlmctl integration settings): skip the daemon half, steps 2-8b.
if [ "$CLAUDE_ONLY" = 1 ]; then
    echo "steps 2-8b skipped (--claude-only: the Claude Code steps only)"
else
echo "[2/11] python environment (venv)"
VENV_PY=$REPO/.venv/bin/python
if [ -x "$VENV_PY" ] && "$VENV_PY" -c "import mcp, uvicorn" 2>/dev/null; then
    VERS=$("$VENV_PY" -c "import importlib.metadata as m; print('mcp '+m.version('mcp')+', uvicorn '+m.version('uvicorn'))" 2>/dev/null)
    ok "venv present with deps (${VERS:-mcp, uvicorn importable})"
elif [ "$REFRESH" = 1 ]; then
    bad "no working venv at $REPO/.venv: --refresh does not create a venv (the release updater makes each version's venv before switching)"
elif act "create $REPO/.venv from requirements.txt"; then
    if command -v uv >/dev/null; then
        uv venv "$REPO/.venv" >/dev/null && uv pip install --python "$VENV_PY" -r "$REPO/requirements.txt" >/dev/null
    else
        python3 -m venv "$REPO/.venv" && "$REPO/.venv/bin/pip" install -q -r "$REPO/requirements.txt"
    fi
    "$VENV_PY" -c "import mcp, uvicorn" 2>/dev/null && ok "venv ready" || bad "venv install failed — check $REPO/.venv"
fi

echo "[3/11] igorlmctl on PATH (~/.local/bin/igorlmctl)"
CTL_LINK=$HOME/.local/bin/igorlmctl
CTL_TARGET=$REPO/bin/igorlmctl
CTL_COLLISION=0; CTL_STALE=0; CTL_WAS=""
# ctl_link_write — point the link at this tree (-n: never descend into a link to a directory).
ctl_link_write() {
    mkdir -p "$HOME/.local/bin" && ln -sfn "$CTL_TARGET" "$CTL_LINK" &&
        [ "$(link_target "$CTL_LINK" 2>/dev/null)" = "$CTL_TARGET" ]
}
if [ -e "$CTL_LINK" ] || [ -L "$CTL_LINK" ]; then
    CTL_CURRENT=$(link_target "$CTL_LINK" 2>/dev/null)
    if [ "$CTL_CURRENT" != "$CTL_TARGET" ]; then
        CTL_WAS=$(readlink "$CTL_LINK" 2>/dev/null)
        # A leftover IgorLM link (an uninstalled or deleted checkout that nothing live claims,
        # lib/ctl_link.sh FR-8) is replaced; anything else is a collision, as always.
        if CTL_WHY=$(ctl_link_stale "$CTL_LINK" "$REPO" "$HOME"); then
            CTL_STALE=1
        else
            CTL_COLLISION=1
            echo "  ⚠ pre-existing ~/.local/bin/igorlmctl does not point into this repo:"
            echo "      current: $CTL_LINK -> ${CTL_CURRENT:-<unreadable>}"
            [ -n "$CTL_WHY" ] && echo "      kept: $CTL_WHY"
        fi
    fi
fi
if [ "$CTL_COLLISION" = 1 ] && [ "$FORCE" != 1 ]; then
    collision "igorlmctl symlink collision — not overwritten (re-run with --force to replace it)"
elif [ -e "$CTL_LINK" ] && [ "$(link_target "$CTL_LINK" 2>/dev/null)" = "$CTL_TARGET" ]; then
    ok "~/.local/bin/igorlmctl -> this repo"
elif [ "$CTL_STALE" = 1 ]; then
    if [ "$CHECK" = 1 ]; then
        todo "would replace the stale link ~/.local/bin/igorlmctl (was -> $CTL_WAS) with -> $CTL_TARGET"
    elif ctl_link_write; then
        ok "replaced the stale link ~/.local/bin/igorlmctl (was -> $CTL_WAS)"
    else
        bad "failed to replace the stale link $CTL_LINK (-> $CTL_WAS)"
    fi
elif act "$([ "$CTL_COLLISION" = 1 ] && echo "--force: replace the foreign symlink above, then symlink ~/.local/bin/igorlmctl -> $CTL_TARGET" || echo "symlink ~/.local/bin/igorlmctl -> $CTL_TARGET")"; then
    ctl_link_write && ok "symlinked ~/.local/bin/igorlmctl -> this repo" || bad "failed to symlink $CTL_LINK"
fi
for f in "$REPO/bin/igorlmctl" "$REPO/bin/igorlm-describe" "$REPO/igorlm/gates/read_gate.sh"; do
    if [ -x "$f" ]; then
        ok "executable: $(basename "$f")"
    elif act "chmod +x $f"; then
        chmod +x "$f" && ok "made executable: $(basename "$f")" || bad "chmod +x failed: $f"
    fi
done
case ":$PATH:" in
    *":$HOME/.local/bin:"*) ok "~/.local/bin is on PATH" ;;
    *) todo "~/.local/bin is not on PATH — add it: echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.bashrc (then restart your shell)" ;;
esac

# FR-15 (feature_vram_tiers Task 4.4): the chat entry is the catalog's pick for this machine's
# card. `installer-pins --card` reads the card (H5's read-only nvidia-smi query; sysfs only to word
# the line) and prints the CHAT_* pins chat_for_machine picks, the download size and one card
# line. No card read: the largest approved entry, the defaults above. IGORLM_CHAT_MODEL or
# IGORLM_CHAT_GET (a model of the user's own) keeps the defaults and reads no card, so CHAT_GET
# always belongs to CHAT_MODEL; IGORLM_CHAT_CTX and _PARALLEL still win over the pick. Only these
# keys are taken, and the CLI shell-quotes every value (shlex.quote) and refuses a value with a
# line break, so the eval only assigns. The card read's stderr goes to a temp file that a trap
# removes on Ctrl-C/TERM too (an interrupted install still exits non-zero: 130/143); the trap is
# reset right after the read. The /dev/null fallback (mktemp failed) is never removed.
card_err_rm() { [ "$CARD_ERR" = /dev/null ] || rm -f "$CARD_ERR"; }
CHAT_DOWNLOAD="~14 GB"; CARD_LINE=""; CARD_STATUS=todo
if [ "$REFRESH" != 1 ] && [ -z "${IGORLM_CHAT_MODEL:-}${IGORLM_CHAT_GET:-}" ]; then
    unset CARDPIN_CHAT_MODEL CARDPIN_CHAT_GET CARDPIN_CHAT_CTX CARDPIN_CHAT_PARALLEL \
        CARDPIN_CHAT_DOWNLOAD CARDPIN_CARD_STATUS CARDPIN_CARD_LINE
    CARD_ERR=$(mktemp -t igorlm-card.XXXXXX) || CARD_ERR=/dev/null
    trap card_err_rm EXIT
    trap 'card_err_rm; exit 130' INT
    trap 'card_err_rm; exit 143' TERM
    if CARD_PINS=$(cd "$REPO" && python3 -m igorlm.catalog installer-pins --card 2>"$CARD_ERR"); then
        while IFS= read -r pin; do
            case "$pin" in
                CHAT_MODEL=*|CHAT_GET=*|CHAT_CTX=*|CHAT_PARALLEL=*|CHAT_DOWNLOAD=*|CARD_STATUS=*|CARD_LINE=*)
                    eval "CARDPIN_$pin" ;;
            esac
        done <<<"$CARD_PINS"
        CHAT_MODEL=${CARDPIN_CHAT_MODEL:-$CHAT_MODEL}
        CHAT_GET=${CARDPIN_CHAT_GET:-$CHAT_GET}
        [ -n "${IGORLM_CHAT_CTX:-}" ] || CHAT_CTX=${CARDPIN_CHAT_CTX:-$CHAT_CTX}
        [ -n "${IGORLM_CHAT_PARALLEL:-}" ] || CHAT_PARALLEL=${CARDPIN_CHAT_PARALLEL:-$CHAT_PARALLEL}
        CHAT_DOWNLOAD=${CARDPIN_CHAT_DOWNLOAD:-$CHAT_DOWNLOAD}
        CARD_LINE=${CARDPIN_CARD_LINE:-}; CARD_STATUS=${CARDPIN_CARD_STATUS:-todo}
        if [ -n "$CARD_LINE" ] && [ -n "${IGORLM_CHAT_CTX:-}" ]; then
            CARD_LINE="$CARD_LINE; IGORLM_CHAT_CTX sets context $CHAT_CTX"
        fi
    else
        CARD_RC=$?
        CARD_WHY=$(sed '/^[[:space:]]*$/d' "$CARD_ERR" 2>/dev/null | head -n 1)
        CARD_LINE="could not choose the chat model for this card (python3 -m igorlm.catalog installer-pins --card, exit $CARD_RC${CARD_WHY:+: $CARD_WHY}): using $CHAT_MODEL"
    fi
    card_err_rm
    trap - EXIT INT TERM
fi

echo "[4/11] LM Studio (local engine)"
if [ -n "$CARD_LINE" ]; then
    if [ "$CARD_STATUS" = ok ]; then ok "$CARD_LINE"; else todo "$CARD_LINE"; fi
fi
if [ "$REFRESH" = 1 ]; then
    todo "skipped (--refresh registers this tree; LM Studio is left as it is)"
elif [ -x "$LMS" ]; then
    ok "lms CLI ($LMS)"
    if up "$LMSTUDIO_URL/v1/models"; then ok "LM Studio API on $LMSTUDIO_URL"
    elif act "lms server start"; then "$LMS" server start >/dev/null 2>&1; sleep 3; up "$LMSTUDIO_URL/v1/models" && ok "LM Studio API up" || bad "LM Studio API did not come up"; fi

    # A LOCAL `lms ls` row of model key $k: the bare key, or one variant `$k@<quant>`, the
    # name LM Studio gives each variant once a key has two on disk (bug_vision_two_variants
    # D-3; igorlm/lms_variants.py's same_model, split on the LAST '@'). Prefix-similar keys
    # (`$k-abliterated`) never match; a $k with its own @quant matches only that variant.
    LMS_LOCAL_MODEL_JQ='def base: sub("@[^@]*$"; ""); def quant: if test("@") then sub("^.*@"; "") | ascii_downcase else null end; .[] | select(.deviceIdentifier == null and (.modelKey | type) == "string") | select((.modelKey | base) == ($k | base) and (($k | quant) == null or (.modelKey | quant) == ($k | quant)))'
    # local_copy KEY — yes | no from this machine's `lms ls --json` rows (deviceIdentifier null:
    # an LM Link peer's row never counts), unknown when lms gives no JSON listing.
    local_copy() {
        local listing
        listing=$("$LMS" ls --json 2>/dev/null) && printf '%s' "$listing" | jq -e 'type == "array"' >/dev/null 2>&1 || { echo unknown; return; }
        if printf '%s' "$listing" | jq -e --arg k "$1" "$LMS_LOCAL_MODEL_JQ" >/dev/null 2>&1; then echo yes; else echo no; fi
    }
    have_model() { [ "$(local_copy "$1")" = yes ]; }
    for pair in "$CHAT_MODEL|$CHAT_GET|$CHAT_DOWNLOAD" "$VISION_MODEL|$VISION_GET|~3.3 GB"; do
        IFS='|' read -r key url size <<<"$pair"
        if have_model "$key"; then ok "model $key downloaded"
        elif [ "$SKIP_MODELS" = 1 ]; then todo "model $key missing (--skip-models): lms get '$url' -y"
        elif act "download $key ($size): lms get $url"; then
            get_out=$("$LMS" get "$url" --yes 2>&1); get_rc=$?
            printf '%s\n' "$get_out" | tail -1
            if have_model "$key"; then ok "downloaded $key"
            elif [ "$get_rc" != 0 ]; then bad "lms get failed (rc=$get_rc): lms get '$url' -y"
            elif printf '%s' "$get_out" | grep -qi 'already downloaded'; then bad "lms get says $key is already downloaded, but lms ls lists no local copy this installer recognizes as $key"
            else bad "lms get finished, but lms ls still lists no local copy of $key: lms get '$url' -y"; fi
        fi
    done

    if "$LMS" ps --json 2>/dev/null | jq -e --arg k "$CHAT_MODEL" '.[] | select(.identifier==$k and .deviceIdentifier==null)' >/dev/null 2>&1; then
        ok "chat model loaded"
    elif have_model "$CHAT_MODEL" && act "lms load $CHAT_MODEL -c $CHAT_CTX --parallel $CHAT_PARALLEL"; then
        "$LMS" load "$CHAT_MODEL" --yes --context-length "$CHAT_CTX" --parallel "$CHAT_PARALLEL" 2>&1 | tr '\r' '\n' | grep -E 'loaded|Error' | tail -1
    fi
    CHAT_LOCAL_COPY=$(local_copy "$CHAT_MODEL")
else
    bad "LM Studio + lms CLI (https://lmstudio.ai; then: lms bootstrap)"
    todo "skipping model/API checks until lms is installed"
fi

echo "[5/11] engine configuration"
CONFIG=$HOME/.config/igorlm/backends.toml
if [ "$REFRESH" = 1 ]; then
    todo "skipped (--refresh; the engine configuration is the user's and shared by every version)"
elif [ -f "$CONFIG" ]; then
    ok "backends.toml present ($CONFIG) — never overwritten by this installer"
elif act "write $CONFIG naming $CHAT_MODEL (context $CHAT_CTX; local copy: $CHAT_LOCAL_COPY) with python3 -m igorlm.backends first-config"; then
    mkdir -p "$(dirname "$CONFIG")"
    # The B/D contract (FR-12): first-config writes CONFIG only when it does not exist, prints
    # one line and exits 0 (written; LM Studio answered), 3 (written; LM Studio unreachable) or 1
    # (error; nothing written). M and N are always ours, never the template's literals.
    # stdout is the contract's one line; stderr (a traceback, a warning) is shown only on failure.
    FC_ERR=$(mktemp -t igorlm-first-config.XXXXXX) || FC_ERR=/dev/null
    FC_OUT=$(cd "$REPO" && python3 -m igorlm.backends first-config "$CONFIG" \
        --chat-model "$CHAT_MODEL" --context "$CHAT_CTX" --local-copy "$CHAT_LOCAL_COPY" \
        --url "$LMSTUDIO_URL" 2>"$FC_ERR")
    FC_RC=$?
    FC_LINE=$(printf '%s\n' "$FC_OUT" | sed '/^[[:space:]]*$/d' | tail -n 1)
    FC_ERRLINE=$(sed '/^[[:space:]]*$/d' "$FC_ERR" 2>/dev/null | tail -n 1); [ "$FC_ERR" = /dev/null ] || rm -f "$FC_ERR"
    FC_WHY="exit $FC_RC"
    [ -n "${FC_LINE}${FC_ERRLINE}" ] && FC_WHY="$FC_WHY: ${FC_LINE:-$FC_ERRLINE}"
    # "Written" is believed only when the file is there (an older igorlm/backends.py without
    # first-config ignores the command and exits 0).
    if { [ "$FC_RC" = 0 ] || [ "$FC_RC" = 3 ]; } && [ ! -f "$CONFIG" ]; then
        FC_WHY="exit $FC_RC, but no file was written${FC_LINE:+ ($FC_LINE)}"; FC_RC=1
    fi
    case "$FC_RC" in
        0) ok "${FC_LINE:-wrote $CONFIG naming $CHAT_MODEL}" ;;
        3) todo "${FC_LINE:-wrote $CONFIG naming $CHAT_MODEL; LM Studio did not answer, IgorLM uses it once LM Studio runs}" ;;
        *) bad "could not write $CONFIG (python3 -m igorlm.backends first-config, $FC_WHY)"
           todo "nothing was written; re-run ./install.sh once the error above is fixed" ;;
    esac
    # FR-13: the approved (or overridden) chat model is not on this machine. The lms get hint
    # only when CHAT_GET belongs to CHAT_MODEL (both the card's pick or the defaults, or
    # IGORLM_CHAT_GET given).
    if [ "$CHAT_LOCAL_COPY" = no ] && { [ "$FC_RC" = 0 ] || [ "$FC_RC" = 3 ]; }; then
        if [ -z "${IGORLM_CHAT_MODEL:-}" ] || [ -n "${IGORLM_CHAT_GET:-}" ]; then
            FC_GET=", or: lms get '$CHAT_GET' -y"
        else FC_GET=""; fi
        todo "the chat model $CHAT_MODEL is not on this machine yet: download it (Settings → Model catalog$FC_GET), or choose an LM Link peer that has it in Settings"
    fi
fi
# Tests only: steps 6-7 enable and restart the REAL user units whatever HOME says, so a test that
# runs steps 4-5 for real (bug_release_install_fresh_findings RTM-02) stops here.
if [ "${IGORLM_INSTALL_STOP_AFTER:-}" = 5 ]; then
    echo "stopped after step 5 (IGORLM_INSTALL_STOP_AFTER=5)"
    [ "$MISSING" = 1 ] && exit 1
    [ "$WARNINGS" = 1 ] && exit 2
    exit 0
fi

echo "[6/11] balancer service (igorlm-balancer.service, :1235)"
# `up :1235` alone proves only that SOMETHING answers there — a foreign checkout's
# balancer satisfies it just as well as ours. Step 7 already learned this for the
# daemon; the balancer needs the same proof, so ask systemd which ExecStart is
# actually running (trailing slash: see install_desktop_entry).
bal_is_ours() {
    systemctl --user is-active igorlm-balancer.service >/dev/null 2>&1 &&
        systemctl --user show -p ExecStart --value igorlm-balancer.service 2>/dev/null |
            grep -qF -- "$REPO/"
}
BAL_UNIT=$HOME/.config/systemd/user/igorlm-balancer.service
BAL_WANT=$(sed "s#__REPO__#$REPO#g" "$REPO/systemd/igorlm-balancer.service")
BAL_COLLISION=0
if [ -f "$BAL_UNIT" ] && ! grep -qF -- "$REPO/" "$BAL_UNIT"; then
    BAL_COLLISION=1
    echo "  ⚠ pre-existing balancer unit — $BAL_UNIT does not point into this repo ($REPO):"
    grep '^ExecStart=' "$BAL_UNIT" 2>/dev/null | sed 's/^/      current: /'
fi
if [ "$BAL_COLLISION" = 1 ] && [ "$FORCE" != 1 ]; then
    collision "igorlm-balancer.service collision — not overwritten (see warning above; re-run with --force to replace it)"
elif [ "$REFRESH" = 1 ]; then
    write_unit_file "$BAL_UNIT" "$BAL_WANT" "balancer unit"
elif [ -f "$BAL_UNIT" ] && [ "$(cat "$BAL_UNIT" 2>/dev/null)" = "$BAL_WANT" ] && bal_is_ours && up http://127.0.0.1:1235/status; then
    ok "balancer unit installed + UP (confirmed running from this repo)"
elif [ ! -f "$BAL_UNIT" ] && up http://127.0.0.1:1235/status; then
    # NOT a `todo`: this branch installs NOTHING, and the balancer is a hard dependency
    # of every chat-path tool (each tool that asks the chat model fails on first use
    # without it). A run that ends here must not print "done." and exit 0.
    bad "port conflict: something already answers on :1235 and it is not this repo's igorlm-balancer.service — find it (ss -ltnp | grep 1235), stop it, then re-run; the balancer unit was NOT installed and every tool call that asks the chat model will fail (describe_image, clew_build, doctor, savings_report and cost_report do not ask it)"
elif act "$([ "$BAL_COLLISION" = 1 ] && echo "--force: overwrite the foreign balancer unit above, then write $BAL_UNIT, enable --now" || echo "write $BAL_UNIT, enable --now")"; then
    mkdir -p "$(dirname "$BAL_UNIT")"
    printf '%s\n' "$BAL_WANT" > "$BAL_UNIT"
    systemctl --user daemon-reload
    systemctl --user enable --now igorlm-balancer.service >/dev/null 2>&1
    systemctl --user restart igorlm-balancer.service
    sleep 3
    if bal_is_ours && up http://127.0.0.1:1235/status; then
        ok "balancer UP on :1235 (confirmed running from this repo)"
    else
        bad "balancer not up from this repo (journalctl --user -u igorlm-balancer; ss -ltnp | grep 1235)"
    fi
fi

echo "[7/11] igorlm daemon service (igorlm.service, :1236)"
UNIT=$HOME/.config/systemd/user/igorlm.service
WANT=$(sed "s#__REPO__#$REPO#g" "$REPO/systemd/igorlm.service")
UNIT_COLLISION=0
if [ -f "$UNIT" ] && ! grep -qF -- "$REPO/" "$UNIT"; then
    UNIT_COLLISION=1
    echo "  ⚠ pre-existing install detected — $UNIT does not point into this repo ($REPO):"
    grep '^ExecStart=' "$UNIT" 2>/dev/null | sed 's/^/      current: /'
fi
if [ "$UNIT_COLLISION" = 1 ] && [ "$FORCE" != 1 ]; then
    collision "igorlm.service collision — not overwritten (see warning above; re-run with --force to replace it)"
elif [ "$REFRESH" = 1 ]; then
    write_unit_file "$UNIT" "$WANT" "daemon unit"
elif [ -f "$UNIT" ] && [ "$(cat "$UNIT" 2>/dev/null)" = "$WANT" ] && systemctl --user is-active igorlm.service >/dev/null 2>&1; then
    ok "daemon unit installed + active"
elif act "$([ "$UNIT_COLLISION" = 1 ] && echo "--force: overwrite the foreign unit above, then write $UNIT, enable --now" || echo "write $UNIT, enable --now")"; then
    mkdir -p "$(dirname "$UNIT")"
    printf '%s\n' "$WANT" > "$UNIT"
    systemctl --user daemon-reload
    systemctl --user enable --now igorlm.service >/dev/null 2>&1
    # `enable --now` is a NO-OP on an already-active unit — it does not restart it. If this
    # branch replaced a FOREIGN unit (--force), the old process would otherwise keep serving
    # :1236 while this script reports success (the exact failure that broke a working install
    # mid-build). restart unconditionally, then prove the NEW unit is what is actually running
    # — `is-active` alone cannot tell our daemon from someone else's.
    systemctl --user restart igorlm.service
    sleep 1
    RUNNING_EXEC=$(systemctl --user show -p ExecStart --value igorlm.service 2>/dev/null)
    if systemctl --user is-active igorlm.service >/dev/null 2>&1 && printf '%s' "$RUNNING_EXEC" | grep -qF -- "$REPO/"; then
        ok "daemon active on :1236 (confirmed running from this repo)"
    else
        bad "daemon not active from this repo after restart (journalctl --user -u igorlm; systemctl --user status igorlm)"
    fi
fi

echo "[8/11] app-grid launcher"
# The app-grid launcher is ONE template, assets/igorlm.desktop.in, which `igorlmctl launcher`
# renders the same way: the "up to date" check compares text, so two copies drifted (they did).
LAUNCHER_WANT=$(sed "s#__REPO__#$REPO#g" "$REPO/assets/igorlm.desktop.in")
if [ -n "$LAUNCHER_WANT" ]; then
    install_desktop_entry "$HOME/.local/share/applications/igorlm.desktop" "app-grid launcher" "$LAUNCHER_WANT"
else
    bad "app-grid launcher template missing ($REPO/assets/igorlm.desktop.in): git -C $REPO checkout -- assets"
fi
if [ "$CHECK" != 1 ]; then
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$HOME/.local/share/applications" 2>/dev/null
fi

echo "[8a/11] legacy tray (the dashboard replaced it: its autostart entry goes, a running one stops)"
# All of the logic is lib/legacy_tray.sh; nothing in it fails the install.
if [ "$REFRESH" = 1 ]; then todo "skipped (--refresh)"; else legacy_tray_step; fi

echo "[8b/11] report refresh timer (headless hosts only; IGORLM_REPORT_TIMER=on|off|auto, --no-report-timer)"
# Keeps ~/.local/state/igorlm/performance-report.html current on a host where nobody opens the
# dashboard to rebuild it.
# All of the logic is lib/report_timer.sh; nothing in it fails the install.
if [ "$REFRESH" = 1 ]; then
    # --refresh writes the timer's unit files only: nothing is enabled or started here (an
    # enabled timer keeps running and reads the new files at the daemon-reload below).
    RT_FILES=("$HOME/.config/systemd/user/igorlm-report.service" "$HOME/.config/systemd/user/igorlm-report.timer")
    RT_BEFORE=$(cat "${RT_FILES[@]}" 2>/dev/null)
    report_timer_decide
    [ "$RT_DECISION" = install ] && report_timer_units
    [ "$RT_BEFORE" = "$(cat "${RT_FILES[@]}" 2>/dev/null)" ] || UNITS_WRITTEN=1
else
    report_timer_step
fi
# --refresh: unit files changed (steps 6, 7, 8b), so systemd re-reads them; the caller starts the units.
if [ "$REFRESH" = 1 ] && [ "${UNITS_WRITTEN:-0}" = 1 ]; then
    if [ "${IGORLM_SKIP_SERVICES:-0}" = 1 ]; then
        todo "IGORLM_SKIP_SERVICES=1 — systemd was not asked to re-read the unit files"
    elif systemctl --user daemon-reload 2>/dev/null; then
        ok "systemd re-read the unit files (the units are started by the updater)"
    else
        bad "systemctl --user daemon-reload failed: the new unit files are not loaded yet"
    fi
fi
fi   # --claude-only

# Who wires Claude Code (FR-5): igorlm/integration.py decides; --plugin asks for plugin and
# --settings for settings. Read as `settings` when it cannot be read, which is today's behaviour.
WIRING=$(integration mode 2>/dev/null) || WIRING=settings
[ "$WIRING" = plugin ] || WIRING=settings
[ "$PLUGIN" = 1 ] && WIRING=plugin
[ "$SETTINGS_WIRING" = 1 ] && WIRING=settings

echo "[8c/11] install pointer (~/.local/state/igorlm/install.json, read by the Claude Code plugin)"
# The plugin's launcher finds this checkout through it (FR-2, FR-4); refreshed on every real run.
if [ "$CHECK" = 1 ]; then PTR=$(integration pointer write --check 2>&1)
else PTR=$(integration pointer write 2>&1); fi
case "$PTR" in
    "would "*) todo "$PTR" ;;
    "install pointer up to date"*|"wrote install pointer"*) ok "$PTR" ;;
    # Only the plugin needs it: a settings-mode install does not fail over it.
    *) if [ "$WIRING" = plugin ]; then bad "${PTR:-could not write the install pointer}"
       else todo "${PTR:-could not write the install pointer} (only the Claude Code plugin reads it)"; fi ;;
esac

echo "[9/11] Claude Code registration"
if [ "$REFRESH" = 1 ]; then
    todo "skipped (--refresh: the registration is http://127.0.0.1:1236/mcp, which names no path)"
elif [ "${HAVE_CLAUDE:-0}" = 0 ]; then
    todo "no claude CLI on this host — nothing to register; point any MCP client at http://127.0.0.1:1236/mcp"
elif claude mcp get igorlm 2>/dev/null | grep -q "http://127.0.0.1:1236/mcp"; then
    ok "registered with Claude Code (user scope)"
elif act "claude mcp add --transport http -s user igorlm http://127.0.0.1:1236/mcp"; then
    claude mcp remove igorlm -s project >/dev/null 2>&1   # retire an old stdio entry, if any
    claude mcp remove igorlm -s user >/dev/null 2>&1
    claude mcp add --transport http -s user igorlm http://127.0.0.1:1236/mcp \
        && ok "registered with Claude Code (user scope — every project)" \
        || bad "claude mcp add failed"
fi

echo "[10/11] Claude Code: gate + briefing hooks (FR-8, opt out with --no-hook)"
SETTINGS=$HOME/.claude/settings.json
# One (event|matcher|command|name|label|timeout) per hook, from lib/hooks.sh's hooks_table (the
# one list, shared with retire and `igorlmctl uninstall`), all through lib/hooks.sh (sourced
# at the top): registered additively, once per exact command path, backed up, staged via
# tmp + mv. The briefing has no matcher, so it applies to every agent type.
mapfile -t HOOKS < <(hooks_table "$REPO")
# Plugin mode retires them instead (plugin_wiring); a refused or failed switch leaves WIRING
# at settings, and the loop below then keeps the settings.json wiring whole.
if [ "${WIRING:-settings}" = plugin ]; then plugin_wiring; fi
if [ "${WIRING:-settings}" = settings ]; then
    for spec in "${HOOKS[@]}"; do
        IFS='|' read -r event matcher cmd name label timeout <<<"$spec"
        if [ "${HAVE_CLAUDE:-0}" = 0 ]; then
            todo "$name hook skipped (no Claude Code on this host)"
        elif [ "$NO_HOOK" = 1 ]; then
            todo "$name hook skipped (--no-hook)"
        elif hooks_has "$SETTINGS" "$event" "$cmd"; then
            ok "$name hook registered"
        elif act "register $event${matcher:+ $matcher} hook in $SETTINGS"; then
            chmod +x "$cmd"
            if result=$(hooks_ensure "$SETTINGS" "$BACKUP_DIR" "$event" "$matcher" "$cmd" \
                                     "$timeout" "$label"); then
                case "$result" in
                    present) ;;
                    "added -") todo "could not back up $SETTINGS — continued (the edit was staged)" ;;
                    *) ok "backed up $(basename "$SETTINGS") -> ${result#added }" ;;
                esac
                ok "$name registered (review with /hooks)"
            else
                bad "failed to update $SETTINGS"
            fi
        fi
    done
fi

echo "[11/11] Claude Code: doctrine (FR-8, opt out with --no-doctrine)"
DOC=$HOME/.claude/CLAUDE.md
DOCTRINE_SRC=$REPO/docs/claude-instructions.md
# Markers, the unmarked-copy signature and the classification all live in lib/doctrine.sh
# (sourced at the top), shared with `igorlmctl update`'s doctrine warning.
if [ "${WIRING:-settings}" = plugin ]; then
    # Retired from CLAUDE.md in step 10 (plugin_wiring); the plugin injects it at SessionStart.
    ok "doctrine delivered by the IgorLM plugin's SessionStart hook, not $DOC (Claude Code wiring: plugin)"
elif [ "${HAVE_CLAUDE:-0}" = 0 ]; then
    todo "doctrine skipped (no Claude Code on this host)"
elif [ "$NO_DOCTRINE" = 1 ]; then
    todo "doctrine skipped (--no-doctrine)"
elif [ ! -f "$DOCTRINE_SRC" ]; then
    todo "doctrine source not present yet ($DOCTRINE_SRC) — nothing to append"
else
    DOC_STATE=$(doctrine_state "$DOC" "$DOCTRINE_SRC")
    case "$DOC_STATE" in
        unmanaged)
            # REFUSED, before any act(): an unmarked copy has no reliable end boundary, so it
            # is never rewritten, and appending the managed block beside it is exactly how
            # hosts ended up with the doctrine twice. Not a failure (exit code unchanged), the
            # same line under --check, and --force does not override it.
            todo "$(doctrine_advice unmanaged "$DOC")" ;;
        duplicate|managed-current|managed-stale)
            [ "$DOC_STATE" = duplicate ] && todo "$(doctrine_advice duplicate "$DOC")"
            if doctrine_block_current "$DOC" "$DOCTRINE_SRC"; then
                ok "doctrine present in $DOC"
            elif act "update the doctrine block in $DOC (source changed since it was installed)"; then
                backup_file "$DOC"
                doctrine_unmarked "$DOC" > "$DOC.tmp" && mv "$DOC.tmp" "$DOC"
                { [ -s "$DOC" ] && printf '\n'; doctrine_block "$DOCTRINE_SRC"; } >> "$DOC"
                ok "doctrine updated"
            fi ;;
        *)  # absent | none
            if [ "${REFRESH:-0}" = 1 ]; then
                todo "no IgorLM doctrine in $DOC: --refresh never appends it (./install.sh does)"
            elif act "append the doctrine block to $DOC"; then
                mkdir -p "$HOME/.claude"
                { [ -f "$DOC" ] && [ -s "$DOC" ] && printf '\n'; doctrine_block "$DOCTRINE_SRC"; } >> "$DOC"
                ok "doctrine installed"
            fi ;;
    esac
fi
# --settings: the mode becomes settings only now, and only when steps 10-11 put both back
# (integration.py checks); until then the plugin keeps running the gates.
if [ "${SETTINGS_WIRING:-0}" = 1 ]; then
    if [ "$CHECK" = 1 ]; then todo "$(integration switch settings --check 2>&1)"
    elif SW=$(integration switch settings 2>&1); then ok "$SW"
    else while IFS= read -r line; do bad "$line"; done <<<"$SW"; fi
fi

echo "──────────────────────────────────────────────────────────"
# The LM Studio setup checklist (feature_lmstudio_setup_assistant FR-S7): read-only, the same
# under --check and a full run. It prints what still wants attention and where the fixes are;
# this installer never runs a fix itself. --check also keeps the checklist's summary file
# unwritten (--no-write). Its exit code is informational and never changes this script's.
if [ "${IGORLM_SKIP_SETUP_SUMMARY:-0}" != 1 ] && [ "$CLAUDE_ONLY" != 1 ] && [ "$REFRESH" != 1 ] && [ -x "$REPO/bin/igorlmctl" ]; then
    echo "LM Studio setup (read-only — the fixes: igorlmctl setup, or Settings → LM Studio)"
    if [ "$CHECK" = 1 ]; then "$REPO/bin/igorlmctl" setup --summary --no-write
    else "$REPO/bin/igorlmctl" setup --summary
    fi 2>/dev/null | sed 's/^/    /'
fi
if [ "$CHECK" = 1 ]; then
    echo "[check] complete — nothing changed"
    [ "$MISSING" = 1 ] && echo "  (hard prerequisites are missing — see the ✗ lines above)"
    [ "$WARNINGS" = 1 ] && echo "  (pre-existing install collision(s) detected — see the ⚠ lines above; re-run with --force to replace them)"
    exit 0
fi
if [ "$CLAUDE_ONLY" != 1 ] && [ "$REFRESH" != 1 ] && [ -x "$REPO/bin/igorlmctl" ]; then "$REPO/bin/igorlmctl" status 2>/dev/null | sed 's/^/    /'; fi
# MISSING is set by bad() at any step (venv install failed, LM Studio never came up, a
# model download failed, the daemon did not end up active, the settings.json patch
# failed, ...), not just step 1 — a real run that hit one of those must never print
# "done" and exit 0. Checked ahead of WARNINGS (a step skipped pending --force is a
# lesser condition than an outright failure) and on a DIFFERENT exit code so the two
# are tellable apart from the shell.
if [ "$MISSING" = 1 ]; then
    echo "install FAILED — one or more steps did not complete (see the ✗ lines above)"
    exit 1
fi
if [ "$WARNINGS" = 1 ]; then
    echo "install finished WITH WARNINGS — some steps were skipped (see ⚠ above); re-run with --force if that pre-existing install should be replaced"
    exit 2
fi
if [ "$REFRESH" = 1 ]; then
    echo "refreshed: every registration names $REPO"
elif [ "${WIRING:-settings}" = plugin ]; then
    echo "done. Claude Code wiring: plugin. New sessions get the igorlm tools; the IgorLM plugin brings the doctrine, the gate hooks and the subagent briefing (install it: README, \"Install with the Claude Code plugin\")."
else
    echo "done. New Claude Code sessions get the igorlm tools, the doctrine, the gate hooks and the subagent briefing automatically."
fi
