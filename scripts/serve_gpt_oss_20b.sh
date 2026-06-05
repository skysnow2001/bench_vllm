#!/usr/bin/env bash
# Serve GPT-OSS-20B for attention-backend throughput comparison.
#
# Usage:
#   scripts/serve_gpt_oss_20b.sh                                    # default: unified attn
#   ATTN_BACKEND=ROCM_ATTN scripts/serve_gpt_oss_20b.sh             # standard FlashAttn
#   ATTN_BACKEND=ROCM_ATTN PORT=8001 scripts/serve_gpt_oss_20b.sh   # side-by-side on :8001
#
# All env-var tunables from serve_model.sh are forwarded; this wrapper just
# pins the model path and sets sensible defaults for GPT-OSS-20B.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL="${MODEL:-/app/models/openai/gpt-oss-20b}"
export SERVED_NAME="${SERVED_NAME:-gpt-oss-20b}"
export TP="${TP:-1}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"

exec "$HERE/serve_model.sh" "$MODEL"
