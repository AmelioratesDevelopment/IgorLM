#!/usr/bin/env bash
# The vision CPU engine check (bug_vision_cpu_engine_vulkan V-1 and V-2), on the laptop, in one run.
#
#   tests/vision_check.sh        logs to spike-results/vision-<time>.log (paste its summary to Claude)
#
# V-1 only reads: which llama-server IgorLM picks, and which GPU backends each LM Studio runtime
# directory carries. V-2 starts a throwaway llama-server on port 1299 (never IgorLM's ports
# 1234-1237, never its services) three ways and sends it one small image each time:
#   today     IgorLM's current argv: expected to abort (rc 134) if the Vulkan GPU is the cause
#   fixed     plus --device none --no-mmproj-offload --no-op-offload: expected to answer on the CPU
#   fixed+vk  plus GGML_VK_VISIBLE_DEVICES="": tells whether that env is safe to add (D-1)
# Keep the chat model loaded (the GPU nearly full) while it runs: that is the failing condition.
set -u
if systemctl --user cat lmstudio-loopback.socket >/dev/null 2>&1; then
    echo "Refusing: this machine serves LM Studio to others (lmstudio-loopback.socket). Laptop only."; exit 2
fi
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RES="$REPO/spike-results"; mkdir -p "$RES"
LOG="$RES/vision-$(date +%Y%m%d-%H%M%S).log"
exec > >(trap '' INT; exec tee -a "$LOG") 2>&1
P=
trap '[ -n "$P" ] && kill "$P" 2>/dev/null' EXIT
trap 'exit 130' INT TERM
gpu() { nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader 2>/dev/null; }
R=~/.lmstudio/extensions/backends

echo "== IgorLM vision check. Log: $LOG"
echo "== GPU now (used, free): $(gpu)"

echo; echo "== V-1: the LM Studio runtimes and their GPU libraries"
ls -1 "$R"
for d in "$R"/llama.cpp-linux*/; do echo "-- $d"; ls -1 "$d" | grep -iE 'ggml|vulkan|cuda|rocm|hip'; done
PICK=$(python3 -c 'import os;r=os.path.expanduser("~/.lmstudio/extensions/backends");b=(None,());[b:=(d,v) for d in os.listdir(r) for t in [d.rsplit("-",1)[-1].split(".")] if d.startswith("llama.cpp-linux") and os.access(os.path.join(r,d,"llama-server"),os.X_OK) and all(p.isdigit() for p in t) for v in [tuple(map(int,t))] if v>b[1]];print(b[0] or "")')
echo "PICK (what IgorLM's code chooses today): $PICK"
echo "-- backends the last vision engine loaded (from IgorLM's vision-server.log):"
grep -aE 'load_backend|ggml_cuda_init|ggml_vulkan: (Found|[0-9]+ =)|using device' ~/.local/state/igorlm/vision-server.log 2>/dev/null | sort | uniq -c
[ -n "$PICK" ] || { echo "no runnable llama.cpp-linux runtime found: stopping"; exit 1; }
B="$R/$PICK"
LD_LIBRARY_PATH="$B" CUDA_VISIBLE_DEVICES= "$B/llama-server" --help 2>&1 | grep -oE -- '--(device|no-mmproj-offload|no-op-offload|list-devices)\b' | sort -u | sed 's/^/supports: /'

W=$(find ~/.lmstudio/models -iname 'Qwen3-VL-4B-Instruct-Q4_K_M.gguf' | head -1)
M=$(ls "$(dirname "$W")"/mmproj-*.gguf 2>/dev/null | head -1)
echo "model: $W"; echo "mmproj: $M"
[ -n "$W" ] && [ -n "$M" ] || { echo "the vision model or its mmproj is missing: stopping"; exit 1; }

v2() {   # $1 mode
    local mode=$1 extra="" vk="" out="$RES/v2-$1.log" rc
    [ "$mode" != today ] && extra="--device none --no-mmproj-offload --no-op-offload"
    [ "$mode" = fixed+vk ] && vk="GGML_VK_VISIBLE_DEVICES="
    echo; echo "== V-2 $mode   (engine log: $out)"
    echo "GPU before: $(gpu)"
    env LD_LIBRARY_PATH="$B" CUDA_VISIBLE_DEVICES= $vk "$B/llama-server" --model "$W" --mmproj "$M" \
        --host 127.0.0.1 --port 1299 --ctx-size 8192 -ngl 0 $extra --parallel 1 --threads 8 \
        --image-max-tokens 1024 >"$out" 2>&1 & P=$!
    local t=0
    until curl -sf http://127.0.0.1:1299/health >/dev/null; do
        kill -0 "$P" 2>/dev/null || break; sleep 1; t=$((t + 1)); [ "$t" -ge 180 ] && break
    done
    echo "GPU after load: $(gpu)"
    if kill -0 "$P" 2>/dev/null; then
        (cd "$REPO" && timeout 150 python3 -c 'import base64,json,time,urllib.request as u;b=base64.b64encode(open("assets/warning.png","rb").read()).decode();t=time.time();r=u.urlopen(u.Request("http://127.0.0.1:1299/v1/chat/completions",json.dumps({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,"+b}},{"type":"text","text":"What shape and colours is this icon? One sentence."}]}],"max_tokens":60}).encode(),{"Content-Type":"application/json"}),timeout=120);print("ANSWER", round(time.time()-t,1),"s:",json.load(r)["choices"][0]["message"]["content"])') \
            || echo "the image request failed"
        sleep 1
    fi
    if kill -0 "$P" 2>/dev/null; then echo "RESULT $mode: ALIVE"; kill "$P"; wait "$P" 2>/dev/null
    else wait "$P"; rc=$?; echo "RESULT $mode: EXITED rc=$rc"; fi
    P=
    echo "GPU after: $(gpu)"
    grep -aiE 'vulkan|cuda|buffer size|assert|abort|terminate|invalid' "$out" | head -12
}
v2 today
v2 fixed
v2 fixed+vk

echo; echo "== summary"; grep -E '^RESULT|^ANSWER|^PICK|^supports' "$LOG"
echo; echo "Done. Paste the summary above to Claude (the full logs are in $RES)."
