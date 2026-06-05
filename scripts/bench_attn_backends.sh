#!/usr/bin/env bash
# Compare ROCM_AITER_UNIFIED_ATTN vs ROCM_ATTN on both models.
#
# Runs the full benchmark matrix (4 concurrency × 3 IO sizes × 100 prompts)
# for each (model, backend) combination — 4 passes total:
#
#   1. Qwen3-1.7B   + ROCM_AITER_UNIFIED_ATTN
#   2. Qwen3-1.7B   + ROCM_ATTN
#   3. GPT-OSS-20B  + ROCM_AITER_UNIFIED_ATTN
#   4. GPT-OSS-20B  + ROCM_ATTN
#
# Each pass starts the server, benchmarks, then tears it down before the
# next pass.
#
# Usage:
#   scripts/bench_attn_backends.sh

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BACKENDS=("ROCM_AITER_UNIFIED_ATTN" "ROCM_ATTN")

echo "================================================================"
echo " Attention Backend Comparison"
echo " Backends : ${BACKENDS[*]}"
echo " Models   : Qwen3-1.7B, GPT-OSS-20B"
echo "================================================================"
echo

for backend in "${BACKENDS[@]}"; do
    echo
    echo "################################################################"
    echo " Qwen3-1.7B  ·  $backend"
    echo "################################################################"
    ATTN_BACKEND="$backend" "$HERE/bench_qwen3_1_7b.sh"

    echo
    echo "################################################################"
    echo " GPT-OSS-20B  ·  $backend"
    echo "################################################################"
    ATTN_BACKEND="$backend" "$HERE/bench_gpt_oss_20b.sh"
done

echo
echo "================================================================"
echo " All 4 passes complete. Results in /app/results/"
echo "================================================================"
