#!/usr/bin/env bash
# Serve Qwen3-1.7B for attention-backend throughput comparison.
#
# Usage:
#   scripts/serve_qwen3_1_7b.sh                                    # default: unified attn
#   ATTN_BACKEND=ROCM_ATTN scripts/serve_qwen3_1_7b.sh             # standard FlashAttn
#   ATTN_BACKEND=ROCM_ATTN PORT=8001 scripts/serve_qwen3_1_7b.sh   # side-by-side on :8001
#
# All env-var tunables from serve_model.sh are forwarded; this wrapper just
# pins the model path and sets sensible defaults for Qwen3-1.7B.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL="${MODEL:-/app/models/Qwen/Qwen3-1.7B}"
export SERVED_NAME="${SERVED_NAME:-qwen3-1.7b}"
export TP="${TP:-1}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

exec "$HERE/serve_model.sh" "$MODEL"
