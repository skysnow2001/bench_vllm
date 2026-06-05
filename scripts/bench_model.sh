#!/usr/bin/env bash
# Throughput-benchmark a running vLLM server with `vllm bench serve`.
#
# Usage:
#   scripts/bench_model.sh <model>
#   MODEL=<model> scripts/bench_model.sh
#
# <model> is the tokenizer / model id used for per-token metrics. It should
# match what the server was launched with. SERVED_NAME defaults to its
# basename and must match the server's --served-model-name.
#
# Tunables (override via env vars):
#   SERVED_NAME    name registered with the server (default: model basename)
#   HOST PORT      server address          (default: localhost:8000)
#   NUM_PROMPTS    total requests          (default: 200)
#   MAX_CONCURRENT cap in-flight requests  (default: unlimited)
#   INPUT_LEN      random prompt length    (default: 1024)
#   OUTPUT_LEN     random output length    (default: 1024)
#   REQUEST_RATE   req/s, or inf for back-to-back (default: inf)
#   NUM_WARMUPS    warmup reqs excluded from stats (default: 10)
#   IGNORE_EOS     1 = force OUTPUT_LEN tokens (default: 1)
#   DATASET_NAME   random | sharegpt | ... (default: random)
#   DATASET_PATH   required for non-random datasets
#
# Examples:
#   scripts/bench_model.sh meta-llama/Llama-3.1-8B-Instruct
#   NUM_PROMPTS=1000 MAX_CONCURRENT=128 scripts/bench_model.sh /app/models/foo

set -euo pipefail

# Force unbuffered output so the tee'd log updates in real time.
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
# Preserve color through the tee pipe (same trick as the serve script).
export FORCE_COLOR="${FORCE_COLOR:-1}"
export CLICOLOR_FORCE="${CLICOLOR_FORCE:-1}"
export PY_COLORS="${PY_COLORS:-1}"
export COLORTERM="${COLORTERM:-truecolor}"
export TERM="${TERM:-xterm-256color}"

# Model: first positional arg wins, else $MODEL env, else error.
MODEL="${1:-${MODEL:-}}"
if [[ -z "$MODEL" ]]; then
    echo "[bench] ERROR: no model given." >&2
    echo "  usage: scripts/bench_model.sh <model>" >&2
    echo "     or: MODEL=<model> scripts/bench_model.sh" >&2
    exit 2
fi

# --- knobs --------------------------------------------------------------
HOST="${HOST:-localhost}"
PORT="${PORT:-8000}"
BASE_URL="${BASE_URL:-http://$HOST:$PORT}"

# Name registered with the server (must match --served-model-name in serve_model.sh).
SERVED_NAME="${SERVED_NAME:-$(basename "$MODEL")}"

NUM_PROMPTS="${NUM_PROMPTS:-200}"
# Empty = unlimited concurrency (matches vllm bench serve's default of None).
MAX_CONCURRENT="${MAX_CONCURRENT:-}"
INPUT_LEN="${INPUT_LEN:-1024}"
OUTPUT_LEN="${OUTPUT_LEN:-1024}"
DATASET_NAME="${DATASET_NAME:-random}"
REQUEST_RATE="${REQUEST_RATE:-inf}"      # inf = back-to-back; or a number = req/s
NUM_WARMUPS="${NUM_WARMUPS:-10}"         # warmup reqs excluded from percentiles
IGNORE_EOS="${IGNORE_EOS:-1}"            # 1 = force OUTPUT_LEN tokens regardless of EOS
SAVE_DETAILED="${SAVE_DETAILED:-0}"      # 1 = include per-request timing in the JSON

# Pick vllm binary from PATH (override with VLLM_BIN).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
VLLM_BIN="${VLLM_BIN:-vllm}"

# Log file (timestamped + 'latest' symlink, same pattern as serve_model.sh).
LOG_DIR="${LOG_DIR:-$REPO/logs}"
mkdir -p "$LOG_DIR"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_FILE="${LOG_FILE:-$LOG_DIR/bench_$TS.log}"
ln -sfn "$(basename "$LOG_FILE")" "$LOG_DIR/bench_latest.log"

# Benchmark JSON results go in results/ with a name encoding model + run params.
RESULTS_DIR="${RESULTS_DIR:-$REPO/results}"
mkdir -p "$RESULTS_DIR"
RESULT_MODEL_TAG="$(echo "$SERVED_NAME" | tr '/ ' '--')"
RESULT_CONC="${MAX_CONCURRENT:-unlimited}"
RESULT_NAME="${RESULT_MODEL_TAG}_np${NUM_PROMPTS}_conc${RESULT_CONC}_in${INPUT_LEN}_out${OUTPUT_LEN}_${TS}.json"

# --- preflight: is the server up? ---------------------------------------
preflight() {
    local code
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 \
           "$BASE_URL/v1/models" 2>/dev/null || true)
    if [[ "$code" != "200" ]]; then
        echo "[bench] ERROR: server at $BASE_URL/v1/models returned HTTP $code" >&2
        echo "[bench]        is scripts/serve_model.sh running?"               >&2
        exit 1
    fi
}

# --- dataset-specific args ----------------------------------------------
dataset_args() {
    case "$DATASET_NAME" in
        random)
            echo "--random-input-len $INPUT_LEN --random-output-len $OUTPUT_LEN"
            ;;
        *)
            # sharegpt, sonnet, hf, … all need a dataset path.
            if [[ -z "${DATASET_PATH:-}" ]]; then
                echo "[bench] ERROR: DATASET_NAME=$DATASET_NAME needs DATASET_PATH=…" >&2
                exit 2
            fi
            echo "--dataset-path $DATASET_PATH"
            ;;
    esac
}

# --- main ----------------------------------------------------------------
echo "[bench] log=$LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1

preflight

# Optional flags (array so empties don't expand to a stray "").
opt_args=()
[[ "$IGNORE_EOS"    == "1" ]] && opt_args+=(--ignore-eos)
[[ "$SAVE_DETAILED" == "1" ]] && opt_args+=(--save-detailed)
[[ "$NUM_WARMUPS"   -gt 0  ]] && opt_args+=(--num-warmups "$NUM_WARMUPS")
[[ -n "$MAX_CONCURRENT" ]]    && opt_args+=(--max-concurrency "$MAX_CONCURRENT")

# shellcheck disable=SC2207
extra=($(dataset_args))

echo "[bench] vllm bench serve"
echo "  base_url       : $BASE_URL"
echo "  served_name    : $SERVED_NAME"
echo "  model (tok)    : $MODEL"
echo "  dataset        : $DATASET_NAME"
echo "  num_prompts    : $NUM_PROMPTS"
echo "  max_concurrent : ${MAX_CONCURRENT:-unlimited}"
echo "  input_len      : $INPUT_LEN  (random-mode only)"
echo "  output_len     : $OUTPUT_LEN  (random-mode only)"
echo "  request_rate   : $REQUEST_RATE"
echo "  num_warmups    : $NUM_WARMUPS  (excluded from percentiles)"
echo "  ignore_eos     : $IGNORE_EOS   (1=force OUTPUT_LEN tokens)"
echo

"$VLLM_BIN" bench serve \
    --base-url "$BASE_URL" \
    --endpoint /v1/completions \
    --model "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --dataset-name "$DATASET_NAME" \
    --num-prompts "$NUM_PROMPTS" \
    --request-rate "$REQUEST_RATE" \
    --percentile-metrics 'ttft,tpot,itl,e2el' \
    --metric-percentiles '50,90,95,99' \
    --save-result \
    --result-dir "$RESULTS_DIR" \
    --result-filename "$RESULT_NAME" \
    --trust-remote-code \
    "${opt_args[@]}" \
    "${extra[@]}"

# Pretty-print the result JSON in place (vllm writes it single-line).
result_path="$RESULTS_DIR/$RESULT_NAME"
if [[ -f "$result_path" ]]; then
    python3 -m json.tool "$result_path" "$result_path.tmp" \
        && mv "$result_path.tmp" "$result_path"
    echo "[bench] result saved: $result_path"
else
    echo "[bench] WARNING: expected result file not found: $result_path" >&2
fi
