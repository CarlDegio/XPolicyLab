#!/usr/bin/env bash
set -euo pipefail

mode=${1:?Usage: train_color_order.sh <language|icl> [seed] [gpu_ids] [extra train.py args...]}
seed=${2:-0}
gpu_ids=${3:-0,1,2,3,4,5,6,7}
if [[ "$mode" != language && "$mode" != icl ]]; then
    echo "Expected language or icl" >&2
    exit 2
fi
if [[ $# -ge 3 ]]; then shift 3; else shift "$#"; fi
IFS=',' read -r -a devices <<< "$gpu_ids"
if [[ ${#devices[@]} -ne 8 ]]; then
    echo "These presets require eight visible GPUs (FSDP=8)." >&2
    exit 2
fi
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_ROOT="$(cd "$POLICY_DIR/../../.." && pwd)"
config="pi05_color_order_${mode}"
run_name="color_order-${mode}-aloha_agilex-joint-${seed}"
export CUDA_VISIBLE_DEVICES="$gpu_ids"
export PYTHONPATH="${BENCH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
# Keep W&B API, metric streaming, and GCS uploads independent of the proxy.
# Merge both spellings because Python and the W&B Go service use different precedence.
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}${no_proxy:+${no_proxy},}wandb.ai,.wandb.ai,storage.googleapis.com,.storage.googleapis.com"
export no_proxy="$NO_PROXY"
source "$POLICY_DIR/setup_color_order_data_env.sh"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
LOCAL_CACHE_ROOT="${OPENPI_LOCAL_CACHE_ROOT:-/tmp/openpi-cache-$(hostname)}"
export JAX_COMPILATION_CACHE_DIR="$LOCAL_CACHE_ROOT/jax"
mkdir -p "$HF_DATASETS_CACHE" "$JAX_COMPILATION_CACHE_DIR"
cd "$POLICY_DIR/openpi"
uv run --no-sync scripts/train.py "$config" \
    --exp-name="$run_name" \
    --checkpoint-dir-override="$POLICY_DIR/checkpoints/$run_name" \
    --seed="$seed" "$@"
