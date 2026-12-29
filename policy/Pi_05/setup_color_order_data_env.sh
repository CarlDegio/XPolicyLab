#!/usr/bin/env bash
# Source before conversion, normalization, training, or local ICL evaluation.
COLOR_ORDER_POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COLOR_ORDER_WORKSPACE_DIR="$(cd "$COLOR_ORDER_POLICY_DIR/../../.." && pwd)"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$COLOR_ORDER_WORKSPACE_DIR/data/lerobot}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$COLOR_ORDER_WORKSPACE_DIR/data/.cache/huggingface/datasets}"
