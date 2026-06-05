#!/usr/bin/env bash
# Serve an arbitrary model with vLLM.
#
# Usage:
#   scripts/serve_model.sh <model>
#   MODEL=<model> scripts/serve_model.sh
#
# <model> is anything `vllm serve` accepts: a HuggingFace repo id
# (e.g. meta-llama/Llama-3.1-8B-Instruct) or a local path
# (e.g. /app/models/...).
#
# Tunables (override via env vars):
#   SERVED_NAME    name clients use in the OpenAI API (default: model basename)
#   HOST PORT      bind address           (default: 0.0.0.0:8000)
#   TP PP          tensor / pipeline parallel size (default: 1 / 1)
#   MAX_MODEL_LEN  context length         (default: 8192)
#   GPU_MEM_UTIL   gpu memory fraction    (default: 0.92)
#   DTYPE          weight dtype           (default: auto)
#   KV_CACHE_DTYPE kv-cache dtype         (default: auto)
#   ENFORCE_EAGER  1 disables torch.compile / CUDA graphs (default: 0)
#   ATTN_BACKEND   ROCm attention backend (default: ROCM_AITER_UNIFIED_ATTN)
#                    ROCM_AITER_UNIFIED_ATTN  fused Triton sparse-MLA / unified
#                                             attention (VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=1)
#                    ROCM_ATTN                standard ROCm FlashAttention
#                                             (VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=0)
#   EXTRA_VLLM_ARGS  extra args appended verbatim to `vllm serve`

set -euo pipefail

# Force unbuffered Python stdout/stderr so the tee'd log file updates in
# real time instead of in 4-8 KiB chunks.
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

# Tee'ing through a pipe makes vllm/Python see stdout as non-TTY and strip
# ANSI colors. Force-enable color output across the common conventions so
# the terminal stays colored (the log file will then contain raw escape
# sequences — strip with `sed 's/\x1b\[[0-9;]*m//g'` if you need plain text).
export FORCE_COLOR="${FORCE_COLOR:-1}"
export CLICOLOR_FORCE="${CLICOLOR_FORCE:-1}"
export PY_COLORS="${PY_COLORS:-1}"
export COLORTERM="${COLORTERM:-truecolor}"
# Some libs only check TERM != "dumb"; carry the parent's TERM through.
export TERM="${TERM:-xterm-256color}"

# Model: first positional arg wins, else $MODEL env, else error.
MODEL="${1:-${MODEL:-}}"
if [[ -z "$MODEL" ]]; then
    echo "[serve_model] ERROR: no model given." >&2
    echo "  usage: scripts/serve_model.sh <model>" >&2
    echo "     or: MODEL=<model> scripts/serve_model.sh" >&2
    exit 2
fi

SERVED_NAME="${SERVED_NAME:-$(basename "$MODEL")}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
TP="${TP:-1}"
# Pipeline-parallel size. Set PP>1 when the model is too large to fit at the
# desired TP. Total GPUs used = PP * TP.
PP="${PP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
DTYPE="${DTYPE:-auto}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"

# ENFORCE_EAGER=1 disables torch.compile / Inductor / CUDA-graph capture.
# Costs perf but boots faster with no Triton/Inductor surface area; handy
# when bringing up a new model.
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"

# ROCm attention backend. Controls VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION.
#   ROCM_AITER_UNIFIED_ATTN  → unified attention (=1)  [default]
#   ROCM_ATTN                → standard FlashAttention  (=0)
ATTN_BACKEND="${ATTN_BACKEND:-ROCM_AITER_UNIFIED_ATTN}"
case "$ATTN_BACKEND" in
    ROCM_AITER_UNIFIED_ATTN)
        export VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=1
        ;;
    ROCM_ATTN)
        export VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=0
        ;;
    *)
        echo "[serve_model] ERROR: invalid ATTN_BACKEND='$ATTN_BACKEND'" >&2
        echo "  must be one of: ROCM_AITER_UNIFIED_ATTN, ROCM_ATTN" >&2
        exit 2
        ;;
esac

# Pick vllm binary from PATH (override with VLLM_BIN).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
VLLM_BIN="${VLLM_BIN:-vllm}"

# Tee stdout+stderr to logs/serve_model-<UTC-timestamp>.log so the console
# stays interactive while a complete copy lands on disk.
LOG_DIR="${LOG_DIR:-$REPO/logs}"
mkdir -p "$LOG_DIR"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_FILE="${LOG_FILE:-$LOG_DIR/serve_model-$TS.log}"
# Also expose as a "latest" symlink for convenience.
ln -sfn "$(basename "$LOG_FILE")" "$LOG_DIR/serve_model-latest.log"

# Print the banner from a function so we can call it AFTER the tee redirect
# (otherwise the banner only goes to the terminal, not to $LOG_FILE).
print_banner() {
    echo "[serve_model] vllm bin      : $VLLM_BIN"
    echo "[serve_model] model         : $MODEL"
    echo "[serve_model] served name   : $SERVED_NAME"
    echo "[serve_model] tp size       : $TP"
    echo "[serve_model] pp size       : $PP  (total GPUs used: $((TP*PP)))"
    echo "[serve_model] max_model_len : $MAX_MODEL_LEN"
    echo "[serve_model] kv_cache      : $KV_CACHE_DTYPE"
    echo "[serve_model] dtype         : $DTYPE"
    echo "[serve_model] enforce_eager : $ENFORCE_EAGER"
    echo "[serve_model] attn_backend  : $ATTN_BACKEND  (VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=$VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION)"
    echo "[serve_model] host:port     : $HOST:$PORT"
    echo "[serve_model] log file      : $LOG_FILE"
}

# --- cleanup trap ----------------------------------------------------------
#
# vLLM v1 spawns TP workers (and a multiprocessing resource_tracker) via
# Python's `multiprocessing` machinery, which does NOT set
# `prctl(PR_SET_PDEATHSIG, …)` on the children. If this script (or the
# EngineCore parent) is hard-killed while a worker is stuck inside a C/Triton
# extension, the worker won't see SIGTERM until it returns to Python, which
# may be never. The orphaned workers re-parent to PID 1 and keep holding GPU
# memory, which then blocks the next launch.
#
# To make Ctrl-C / SIGTERM actually clean up the whole tree:
#   1. Launch vllm under `setsid` so it becomes the leader of a new session
#      and process group (PGID == vllm's PID).
#   2. Run vllm in the background and `wait` on it so this script stays
#      alive to service signal traps.
#   3. On any exit path, send SIGTERM to the WHOLE process group
#      (`kill -- -PGID`), wait up to 10 s for graceful shutdown, then
#      SIGKILL the group. Finally `pkill` any stragglers as belt-and-braces.
VLLM_PID=""
cleanup() {
    local ec=$?
    trap - EXIT INT TERM HUP
    if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[serve_model] stopping pgrp $VLLM_PID (TERM)…" >&2
        kill -TERM -- "-$VLLM_PID" 2>/dev/null || true
        for _ in 1 2 3 4 5 6 7 8 9 10; do
            kill -0 "$VLLM_PID" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "$VLLM_PID" 2>/dev/null; then
            echo "[serve_model] TERM timed out; sending KILL" >&2
            kill -KILL -- "-$VLLM_PID" 2>/dev/null || true
        fi
    fi
    # Belt-and-braces: reap any vLLM children that escaped the pgrp.
    pkill -9 -f 'VLLM::Worker'                      2>/dev/null || true
    pkill -9 -f 'VLLM::EngineCore'                  2>/dev/null || true
    pkill -9 -f 'multiprocessing\.resource_tracker' 2>/dev/null || true
    exit "$ec"
}
trap cleanup EXIT INT TERM HUP

# stdbuf -oL -eL forces line-buffered stdio on the child even though it's
# attached to a pipe (tee); PYTHONUNBUFFERED handles the Python side.
# `tee -a` appends and flushes per write.
exec > >(tee -a "$LOG_FILE") 2>&1

# Banner AFTER the tee redirect so it lands in BOTH terminal and log file.
print_banner

# Optional extra args (kept as an array so empty values don't turn into a
# stray "" positional that vllm would reject).
EXTRA_ARGS=()
if [[ "$ENFORCE_EAGER" == "1" ]]; then
    EXTRA_ARGS+=(--enforce-eager)
fi
# Append any user-supplied passthrough args (word-split intentionally).
if [[ -n "${EXTRA_VLLM_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARGS+=(${EXTRA_VLLM_ARGS})
fi

# `setsid` creates a new session whose PGID == the new program's PID, so
# `$!` below is the PGID we'll signal in cleanup(). `wait` is interruptible
# by bash signal traps, so Ctrl-C / SIGTERM here will fire cleanup().
setsid stdbuf -oL -eL "$VLLM_BIN" serve "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --host "$HOST" \
    --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --pipeline-parallel-size "$PP" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --dtype "$DTYPE" \
    --kv-cache-dtype "$KV_CACHE_DTYPE" \
    --trust-remote-code \
    "${EXTRA_ARGS[@]}" &
VLLM_PID=$!

# `wait` can return non-zero (e.g. when interrupted by a signal); don't let
# `set -e` short-circuit before we record the exit code for cleanup().
set +e
wait "$VLLM_PID"
ec=$?
set -e
exit "$ec"
