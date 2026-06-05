#!/usr/bin/env bash
# All-in-one: serve Qwen3-1.7B → benchmark → teardown.
#
# Runs 9 benchmark passes (3 concurrency × 3 input/output sizes), 20
# prompts each. Results land in /app/results/.
#
# Usage:
#   scripts/bench_qwen3_1_7b.sh
#   ATTN_BACKEND=ROCM_ATTN scripts/bench_qwen3_1_7b.sh

set -euo pipefail

export PYTHONUNBUFFERED=1
export FORCE_COLOR=1
export CLICOLOR_FORCE=1
export PY_COLORS=1
export COLORTERM=truecolor
export TERM="${TERM:-xterm-256color}"

# ── model / server config ──────────────────────────────────────────────
MODEL="/app/models/Qwen/Qwen3-1.7B"
SERVED_NAME="qwen3-1.7b"
HOST="0.0.0.0"
PORT="${PORT:-8000}"
BASE_URL="http://localhost:$PORT"
TP="${TP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

# ── benchmark matrix ───────────────────────────────────────────────────
NUM_PROMPTS=20
CONCURRENCIES=(1 2 4)
IO_PAIRS=("1024 1024" "2048 2048" "4096 4096")

# ── paths ──────────────────────────────────────────────────────────────
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
# Call vllm.benchmarks.serve's main() directly (the module has no __main__,
# so `python -m vllm.benchmarks.serve` would import-and-exit without running).
# This mirrors what `vllm bench serve` does, minus the full CLI dispatch chain.
BENCH_CMD=("$PYTHON_BIN" -c 'import argparse; from vllm.benchmarks.serve import add_cli_args, main; p=argparse.ArgumentParser(); add_cli_args(p); main(p.parse_args())')

RESULTS_DIR="/app/results"
mkdir -p "$RESULTS_DIR"

LOG_DIR="$REPO/logs"
mkdir -p "$LOG_DIR"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_FILE="$LOG_DIR/bench_qwen3_1_7b_$TS.log"
ln -sfn "$(basename "$LOG_FILE")" "$LOG_DIR/bench_qwen3_1_7b_latest.log"

echo "[qwen3-1.7b] log=$LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1

# ── cleanup trap ───────────────────────────────────────────────────────
SERVER_PID=""
cleanup() {
    local ec=$?
    trap - EXIT INT TERM HUP
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[qwen3-1.7b] stopping server pgrp $SERVER_PID …" >&2
        kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 10); do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        kill -0 "$SERVER_PID" 2>/dev/null && kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
    fi
    pkill -9 -f 'VLLM::Worker'                      2>/dev/null || true
    pkill -9 -f 'VLLM::EngineCore'                  2>/dev/null || true
    pkill -9 -f 'multiprocessing\.resource_tracker' 2>/dev/null || true
    exit "$ec"
}
trap cleanup EXIT INT TERM HUP

# ── start server ───────────────────────────────────────────────────────
echo "[qwen3-1.7b] starting server …"

export MODEL SERVED_NAME HOST PORT TP MAX_MODEL_LEN
setsid "$HERE/serve_model.sh" "$MODEL" &
SERVER_PID=$!

echo "[qwen3-1.7b] server pid=$SERVER_PID, waiting for readiness …"

deadline=$((SECONDS + 300))
while (( SECONDS < deadline )); do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 \
           "$BASE_URL/health" 2>/dev/null || true)
    [[ "$code" == "200" ]] && break
    # Make sure the server process hasn't died
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[qwen3-1.7b] ERROR: server process died before becoming ready" >&2
        exit 1
    fi
    sleep 5
done

code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 \
       "$BASE_URL/health" 2>/dev/null || true)
if [[ "$code" != "200" ]]; then
    echo "[qwen3-1.7b] ERROR: server not ready after 5 min (HTTP $code)" >&2
    exit 1
fi
echo "[qwen3-1.7b] server ready ✓"

# ── run benchmark matrix ───────────────────────────────────────────────
result_files=()

for io in "${IO_PAIRS[@]}"; do
    read -r IN_LEN OUT_LEN <<< "$io"
    for conc in "${CONCURRENCIES[@]}"; do
        BACKEND_TAG="${ATTN_BACKEND:-ROCM_AITER_UNIFIED_ATTN}"
        RESULT_NAME="${SERVED_NAME}_${BACKEND_TAG}_np${NUM_PROMPTS}_conc${conc}_in${IN_LEN}_out${OUT_LEN}_${TS}.json"

        # Resume support: if a prior result for this exact combo already
        # exists (any timestamp) and had successful requests, skip it.
        # Glob-based (not `ls`) so an empty match can't trip `set -e`; the
        # last assigned match wins (ISO timestamps sort ascending = latest).
        existing=""
        for cand in "$RESULTS_DIR/${SERVED_NAME}_${BACKEND_TAG}_np${NUM_PROMPTS}_conc${conc}_in${IN_LEN}_out${OUT_LEN}_"*.json; do
            [[ -e "$cand" ]] && existing="$cand"
        done
        if [[ -n "$existing" ]] && \
           [[ "$(python3 -c "import json;print(json.load(open('$existing')).get('completed',0))" 2>/dev/null)" -gt 0 ]]; then
            echo "[qwen3-1.7b] skip in=${IN_LEN} out=${OUT_LEN} conc=${conc} (already done: $(basename "$existing"))"
            result_files+=("$existing")
            continue
        fi

        echo
        echo "================================================================"
        echo "[qwen3-1.7b] in=${IN_LEN} out=${OUT_LEN} conc=${conc}"
        echo "================================================================"

        PYTHONPATH=/app/vllm "${BENCH_CMD[@]}" \
            --base-url "$BASE_URL" \
            --endpoint /v1/completions \
            --model "$MODEL" \
            --served-model-name "$SERVED_NAME" \
            --dataset-name random \
            --random-input-len "$IN_LEN" \
            --random-output-len "$OUT_LEN" \
            --num-prompts "$NUM_PROMPTS" \
            --request-rate inf \
            --max-concurrency "$conc" \
            --num-warmups 5 \
            --ignore-eos \
            --percentile-metrics 'ttft,tpot,itl,e2el' \
            --metric-percentiles '50,90,95,99' \
            --metadata attn_backend="$BACKEND_TAG" \
            --save-result \
            --result-dir "$RESULTS_DIR" \
            --result-filename "$RESULT_NAME" || true

        result_path="$RESULTS_DIR/$RESULT_NAME"
        if [[ -f "$result_path" ]]; then
            python3 -m json.tool "$result_path" "$result_path.tmp" \
                && mv "$result_path.tmp" "$result_path"
            result_files+=("$result_path")
        fi
    done
done

# ── summary table ──────────────────────────────────────────────────────
echo
echo "================================================================"
echo "[qwen3-1.7b] BENCHMARK SUMMARY"
echo "================================================================"
printf "%-8s  %-8s  %-6s  %10s  %10s  %10s  %10s\n" \
       "InLen" "OutLen" "Conc" "Thr(req/s)" "TTFT(ms)" "TPOT(ms)" "E2EL(ms)"
echo "------------------------------------------------------------------------"
for f in "${result_files[@]}"; do
    python3 -c "
import json
with open('$f') as fh:
    d = json.load(fh)
conc = d.get('max_concurrency', '?')
thr  = d.get('request_throughput', 0)
ttft = d.get('mean_ttft_ms', 0)
tpot = d.get('mean_tpot_ms', 0)
e2el = d.get('mean_e2el_ms', 0)
il   = d.get('random_input_len', '?')
ol   = d.get('random_output_len', '?')
print(f'{il:<8}  {ol:<8}  {conc:<6}  {thr:10.2f}  {ttft:10.2f}  {tpot:10.2f}  {e2el:10.2f}')
" 2>/dev/null || true
done
echo
echo "[qwen3-1.7b] results in: $RESULTS_DIR"
echo "[qwen3-1.7b] done — server will be stopped."
