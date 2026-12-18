#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

INDEX_PATH="${INDEX_PATH:-assets/evaluation_index_extrapolation/dl3dv/dl3dv_ctx2_tgt1_n10.json}"
MASK_ROOT="${MASK_ROOT:-outputs-5-14/ablation_study-3/gscompleter/dl3dv_ctx2_tgt1_n10_w_dilation}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/region_crop_ratios_dl3dv}"
LIMIT="${LIMIT:-0}"

[[ -f "$INDEX_PATH" ]] || { echo "Missing INDEX_PATH: $INDEX_PATH" >&2; exit 1; }
[[ -d "$MASK_ROOT" ]] || { echo "Missing MASK_ROOT: $MASK_ROOT" >&2; exit 1; }
[[ "$LIMIT" =~ ^[0-9]+$ ]] || { echo "LIMIT must be a non-negative integer" >&2; exit 1; }

python tools/summarize_region_crop_ratios.py \
  --index "$INDEX_PATH" \
  --mask-root "$MASK_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --limit "$LIMIT"
