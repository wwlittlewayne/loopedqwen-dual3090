#!/bin/bash
# VM105: Looped Qwen3.8-27B (vLLM plugin, venv ~/vllm-lp) — dev launcher + systemd "serve" mode.
# usage: launch_looped.sh start [T=3] [omega=0.15] [TP=1] [base=w4|int6]   dev instance on :8083 (stops the default service first)
#        launch_looped.sh serve [T] [omega] [TP] [base]                   foreground, for systemd (qwen38-27b.service)
#        launch_looped.sh stop                                            stop the dev instance, restart the default service
#        launch_looped.sh status
#   base=w4   : Qwen3.8-27B-W4A16-AutoRound (18.1 GiB; the only base that fits a single 3090, TP=1)
#   base=int6 : Qwen3.8-27B-INT6-Flat-AutoRound (21.3 GiB; needs TP=2; vllm-lp patched by hy4x/patch_looped_int6.py)
# env switches (hy4x):
#   SPEC_K=3          MTP speculative decoding with k draft tokens (T=1 -> ~120 tok/s)
#   PERT=1            per-request pass count: positional T = ALLOCATED max (use 4 = adapter T_max); each request sends
#                     "vllm_xargs": {"looped_passes": k}; PERT_DEFAULT (default 1) is used when a request does not say.
#   CTX=..., SEQS=..., UTIL=..., EXTRA_ARGS="...", AOT=0/1, PORT=8083, SERVED_NAME=looped-qwen3.8-27b
# recommended: PERT=1 SPEC_K=3 CTX=16384 SEQS=16 bash ~/launch_looped.sh start 4 0.15 2 int6
# GPU rule: one big model per GPU — `start` stops the default 27B service first and waits until VRAM is free.
set -u
V=/home/zhouwen/vllm-lp
# CUDA toolkit shipped inside the venv (pip cuda-toolkit). Humming (6-bit WNA16 kernels of the INT6 base) JIT-compiles
# with NVRTC and needs libnvrtc-builtins.so.13.0 on the loader path -> put cu13/lib on LD_LIBRARY_PATH.
# Do NOT export CUDA_HOME / put nvcc on PATH: that enables FlashInfer JIT, whose build fails because the venv's
# nvcc (13.0) and CCCL headers (13.3) mismatch. Without nvcc vLLM disables FlashInfer and uses FLASH_ATTN.
CU13=$V/lib/python3.12/site-packages/nvidia/cu13
BASE_W4=/mnt/aimodels/models/qwen38-27b-vllm/models/Qwen3.8-27B-W4A16-AutoRound
BASE_INT6=/mnt/aimodels/models/_backup_vm101/qwen38-27b-rtx3090/models/Qwen3.8-27B-INT6-Flat-AutoRound
CKPT=/mnt/aimodels/models/looped-qwen3.8-27b/v3.1/ckpt_200.safetensors
DEV_PORT=8083
PORT=${PORT:-$DEV_PORT}
SERVED_NAME=${SERVED_NAME:-looped-qwen3.8-27b}
LOG=/home/zhouwen/looped-vllm.log
GPU0=GPU-564b340a-a63b-e450-df3f-6a09d754d0d2
health() { curl -s -o /dev/null -w '%{http_code}' --max-time 4 "http://127.0.0.1:$1/health"; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END{print s+0}'; }

# dev instances always run on DEV_PORT; the systemd default service (serve mode) runs on its own port and is left alone
stop_looped() {
    for p in $(pgrep -f "vllm-lp/bin/python.*vllm serve.*--port $DEV_PORT" | sort -u); do kill "$p" 2>/dev/null; done
    for i in $(seq 1 30); do [ "$(gpu_used)" -lt 1500 ] && break; sleep 2; done
    for p in $(pgrep -f "VLLM::EngineCore|vllm-lp/bin/python.*vllm serve.*--port $DEV_PORT" | sort -u); do kill -9 "$p" 2>/dev/null; done
    sleep 2; echo "looped dev instance stopped; VRAM total $(gpu_used) MiB"
}

# resolve T/omega/TP/base + env switches into shell variables and exports (shared by start and serve)
resolve_config() {
    T=${1:-3}; OM=${2:-0.15}; TP=${3:-1}; BASESEL=${4:-w4}
    case "$BASESEL" in
        w4)   BASE=$BASE_W4 ;;
        int6) BASE=$BASE_INT6; [ "$TP" = "1" ] && { echo "[looped] ERROR: the INT6 base (21.3 GiB) needs TP=2" >&2; exit 1; } ;;
        *)    echo "[looped] ERROR: unknown base '$BASESEL' (w4|int6)" >&2; exit 1 ;;
    esac
    [ "$TP" = "1" ] && GPUS="$GPU0" || GPUS="0,1"     # TP=2: both 3090s (NVLink); the plugin is patched for TP (hy4x)
    if [ "$TP" = "1" ]; then CTXD=12288; SEQSD=8; UTILD=0.96; else CTXD=65536; SEQSD=32; UTILD=0.92; fi
    CTX=${CTX:-$CTXD}; SEQS=${SEQS:-$SEQSD}; UTIL=${UTIL:-$UTILD}
    SPEC_ARGS=()
    [ -n "${SPEC_K:-}" ] && SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$SPEC_K}")
    # shellcheck disable=SC2206
    EXTRA=(${EXTRA_ARGS:-})                     # env EXTRA_ARGS: any extra vllm-serve flags (space separated, no quotes inside)
    # AOT compile artifacts are keyed by (vllm version, forward qualname, first line): one artifact per per-T unit, so with
    # PERT the warm start skips Dynamo tracing and compiles (~100 s instead of ~230 s). The plain fixed-T server shares one
    # key across T (stale graph, KeyError '0') -> AOT stays off there.
    if [ -n "${PERT:-}" ]; then export VLLM_USE_AOT_COMPILE=${AOT:-1}; else export VLLM_USE_AOT_COMPILE=${AOT:-0}; fi
    # per-request pass count (PERT=1): see the header
    if [ -n "${PERT:-}" ]; then
        export VLLM_LOOPED_PER_REQUEST=1 VLLM_LOOPED_DEFAULT_PASSES=${PERT_DEFAULT:-1}
        EXTRA+=(--no-enable-prefix-caching)
        # each T unit has its own compile-cache namespace (set_model_tag "pert_Tk"), so the vLLM compile cache is safe here
        export VLLM_DISABLE_COMPILE_CACHE=${VLLM_DISABLE_COMPILE_CACHE:-0}
    fi
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$GPUS}   # serve mode: the unit sets the GPU UUIDs
    export HF_HUB_OFFLINE=1
    # adapter + pass-count env for the plugin (must be exported in the main shell: vllm_cmd runs in a subshell)
    if [ "$T" = "stock" ]; then
        unset VLLM_LOOPED_CKPT VLLM_LOOPED_NUM_PASSES VLLM_LOOPED_CD_OMEGA
    else
        export VLLM_LOOPED_CKPT=$CKPT VLLM_LOOPED_NUM_PASSES=$T VLLM_LOOPED_CD_OMEGA=$OM
    fi
    # per-request mode: also serve `<name>-tK` aliases (gateways drop vllm_xargs; the plugin maps the alias to K passes)
    SERVED_ALIASES=""
    if [ -n "${PERT:-}" ]; then
        for k in $(seq 2 "$T"); do SERVED_ALIASES="$SERVED_ALIASES $SERVED_NAME-t$k"; done
    fi
}

vllm_cmd() {   # prints the vllm serve argument vector (without the binary); no exports here (runs in a subshell)
    if [ "$T" = "stock" ]; then
        SERVED_NAME=stock-qwen3.8-27b-w4a16
        printf '%s\n' serve "$BASE" --tensor-parallel-size "$TP" --max-model-len 12288 --max-num-seqs 8 --port "$PORT" --host 0.0.0.0 \
            --served-model-name "$SERVED_NAME" --gpu-memory-utilization 0.96
    else
        # The AOT cache key = (vllm version, forward qualname, line, config hash): it does NOT see the adapter topology
        # (zero-initialized vs loaded LoRA wrappers are different modules). Namespace the config hash by topology via a
        # harmless hf-overrides marker so a stale artifact from another topology can never be loaded (KeyError: 'weight').
        HF_OV='{"architectures":["LoopedQwen3_5ForCausalLM"]}'
        if [ -n "${PERT:-}" ]; then
            HF_OV="{\"architectures\":[\"LoopedQwen3_5ForCausalLM\"],\"hy4x_aot_ns\":\"pert-T$T-adapters\"}"
        else
            HF_OV="{\"architectures\":[\"LoopedQwen3_5ForCausalLM\"],\"hy4x_aot_ns\":\"fixed-T$T\"}"
        fi
        printf '%s\n' serve "$BASE" --hf-overrides "$HF_OV" \
            --tensor-parallel-size "$TP" --max-model-len "$CTX" --max-num-seqs "$SEQS" --port "$PORT" --host 0.0.0.0 \
            --served-model-name "$SERVED_NAME" $SERVED_ALIASES --gpu-memory-utilization "$UTIL" "${SPEC_ARGS[@]}" "${EXTRA[@]}" --disable-log-requests
    fi
}

case "${1:-status}" in
start)
    PORT=$DEV_PORT; SERVED_NAME=looped-qwen3.8-27b
    resolve_config "${2:-}" "${3:-}" "${4:-}" "${5:-}"
    echo "[looped] stopping any previous looped dev instance"
    stop_looped
    echo "[looped] stopping the default 27B service (GPU exclusivity)"
    sudo systemctl stop qwen38-27b.service
    for i in $(seq 1 60); do [ "$(gpu_used)" -lt 1500 ] && { echo "[looped] GPUs free after $((i*2))s"; break; }; sleep 2; done
    [ "$(gpu_used)" -lt 1500 ] || { echo "[looped] ERROR: GPUs still hold $(gpu_used) MiB - refusing to start"; exit 1; }
    mapfile -t CMD < <(vllm_cmd)
    setsid nohup "$V/bin/vllm" "${CMD[@]}" > "$LOG" 2>&1 < /dev/null &
    echo "[looped] launched (T=$T omega=$OM TP=$TP base=$BASESEL ctx=$CTX mtp_k=${SPEC_K:-0} pert=${PERT:-0} default_T=${PERT_DEFAULT:-$T} extra='${EXTRA_ARGS:-}') pid $!, log $LOG"
    t0=$(date +%s)
    for i in $(seq 1 120); do
        [ "$(health $PORT)" = 200 ] && { echo "[looped] READY after $(( $(date +%s) - t0 ))s"; break; }
        pgrep -f 'vllm serve.*(LoopedQwen3_5|Qwen3.8-27B-W4A16)' >/dev/null || { echo "[looped] SERVER DIED - log tail:"; grep -v -E '^(INFO|WARNING)' "$LOG" | tail -25 | cut -c1-240; exit 1; }
        sleep 5
    done
    [ "$(health $PORT)" = 200 ] || { echo "[looped] not healthy after 10 min; log tail:"; tail -15 "$LOG" | cut -c1-240; exit 1; }
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
    python3 - "$PORT" "$SERVED_NAME" <<'PY'
import json, sys, urllib.request
req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % sys.argv[1],
    data=json.dumps({"model": sys.argv[2], "messages": [{"role": "user", "content": "What is 2+2? Answer with just the number."}],
                     "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}}).encode(),
    headers={"Content-Type": "application/json"})
d = json.loads(urllib.request.urlopen(req, timeout=180).read())
print("smoke:", repr(d["choices"][0]["message"].get("content")), d.get("usage"))
PY
    ;;
serve)
    # systemd mode (qwen38-27b.service): foreground exec, logs to journald. The unit must not export CUDA_HOME or put the
    # old venv's nvcc on PATH (FlashInfer JIT would trigger and fail) — the launcher enforces the loader path itself.
    resolve_config "${2:-}" "${3:-}" "${4:-}" "${5:-}"
    unset CUDA_HOME CUDA_PATH
    export LD_LIBRARY_PATH=$CU13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
    echo "[looped] serve: T_alloc=$T omega=$OM TP=$TP base=$BASESEL ctx=$CTX seqs=$SEQS util=$UTIL mtp_k=${SPEC_K:-0} pert=${PERT:-0} default_T=${PERT_DEFAULT:-$T} port=$PORT name=$SERVED_NAME aot=${VLLM_USE_AOT_COMPILE}" >&2
    mapfile -t CMD < <(vllm_cmd)
    exec "$V/bin/vllm" "${CMD[@]}"
    ;;
stop)
    stop_looped
    echo "[looped] restarting the default 27B service"
    sudo systemctl restart qwen38-27b.service
    for i in $(seq 1 120); do [ "$(health 8081)" = 200 ] && { echo "[looped] default 27B back after $((i*5))s"; break; }; sleep 5; done
    ;;
status)
    echo "default service: $(systemctl show -p ActiveState --value qwen38-27b.service)  :8081 health=$(health 8081)  model=$(curl -s --max-time 4 http://127.0.0.1:8081/v1/models | python3 -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])' 2>/dev/null)"
    echo "dev instance:    health=$(health $DEV_PORT)"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
    echo "last dev log lines:"; grep -E 'looped|Looped|passes|T=|workspace' "$LOG" 2>/dev/null | grep -v -E '^(INFO|WARNING) ' | tail -6 | cut -c1-220
    ;;
esac
