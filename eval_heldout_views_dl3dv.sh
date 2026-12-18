#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

GPU="${GPU:-0}"
DATA_ROOT="${DATA_ROOT:-datasets/dl3dv}"
INDEX_PATH="${INDEX_PATH:-assets/evaluation_index_extrapolation/dl3dv/dl3dv_ctx2_tgt1_n10.json}"
CHECKPOINT="${CHECKPOINT:-pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth}"
HELDOUT_COUNT="${HELDOUT_COUNT:-1}"
HELDOUT_WINDOW="${HELDOUT_WINDOW:-10}"
HELDOUT_SEED="${HELDOUT_SEED:-42}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/heldout_random_dl3dv_n${HELDOUT_WINDOW}_k${HELDOUT_COUNT}_seed${HELDOUT_SEED}}"
LIMIT="${LIMIT:-}"
SAVE_IMAGES="${SAVE_IMAGES:-0}"

[[ -d "$DATA_ROOT" ]] || { echo "Missing DATA_ROOT: $DATA_ROOT" >&2; exit 1; }
[[ -f "$INDEX_PATH" ]] || { echo "Missing INDEX_PATH: $INDEX_PATH" >&2; exit 1; }
[[ -f "$CHECKPOINT" ]] || { echo "Missing CHECKPOINT: $CHECKPOINT" >&2; exit 1; }
[[ "$HELDOUT_COUNT" =~ ^[1-9][0-9]*$ ]] || { echo "HELDOUT_COUNT must be positive" >&2; exit 1; }
[[ "$HELDOUT_WINDOW" =~ ^[1-9][0-9]*$ ]] || { echo "HELDOUT_WINDOW must be positive" >&2; exit 1; }
[[ "$HELDOUT_SEED" =~ ^(0|[1-9][0-9]*)$ ]] || { echo "HELDOUT_SEED must be a non-negative integer" >&2; exit 1; }
[[ "$SAVE_IMAGES" == 0 || "$SAVE_IMAGES" == 1 ]] || { echo "SAVE_IMAGES must be 0 or 1" >&2; exit 1; }
if [[ -n "$LIMIT" ]]; then
  [[ "$LIMIT" =~ ^[1-9][0-9]*$ ]] || { echo "LIMIT must be positive" >&2; exit 1; }
  export RUNTIME_LIMIT="$LIMIT"
else
  unset RUNTIME_LIMIT || true
fi

HELDOUT_INDEX="$OUTPUT_ROOT/heldout_extrapolation_index.json"
python tools/build_heldout_extrapolation_index.py \
  --input "$INDEX_PATH" --output "$HELDOUT_INDEX" \
  --window "$HELDOUT_WINDOW" --seed "$HELDOUT_SEED" --count "$HELDOUT_COUNT"
echo "DL3DV held-out experiment: fixed context/target from $HELDOUT_INDEX"
echo "Held-out: $HELDOUT_COUNT uniformly sampled view(s) outside the context interval, excluding the target (seed=$HELDOUT_SEED)"

run_case() {
  local method="$1" refinement=false
  local extra=(
    test.using_gscompleter=false
    test.using_stereo_anchor=false
    test.using_depth_alignment=false
    test.using_rc_register=false
    test.using_mv_refinement=false
  )
  case "$method" in
    depthsplat) ;;
    generated-only)
      refinement=true
      extra[1]=test.using_stereo_anchor=true
      ;;
    gscompleter)
      refinement=true
      extra=(
        test.using_gscompleter=true
        test.using_stereo_anchor=true
        test.using_depth_alignment=true
        test.using_rc_register=true
        test.using_mv_refinement=true
      )
      ;;
    *) echo "Unknown method: $method" >&2; return 2 ;;
  esac
  echo "Running $method"
  CUDA_VISIBLE_DEVICES="$GPU" GS_RUNTIME_NO_DEBUG_IO=1 \
  python -m src.infer +experiment=dl3dv \
    mode=test \
    "dataset.roots=[$DATA_ROOT]" \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=2 \
    "dataset.view_sampler.index_path=$HELDOUT_INDEX" \
    "dataset.heldout_view_count=$HELDOUT_COUNT" \
    "dataset.heldout_window=$HELDOUT_WINDOW" \
    "dataset.heldout_seed=$HELDOUT_SEED" \
    model.encoder.num_scales=2 \
    model.encoder.upsample_factor=4 \
    model.encoder.lowest_feature_resolution=8 \
    model.encoder.monodepth_vit_type=vitb \
    "checkpointing.pretrained_model=$CHECKPOINT" \
    "output_dir=$OUTPUT_ROOT/$method" \
    test.compute_scores=true \
    "test.save_image=$SAVE_IMAGES_BOOL" \
    "test.save_gt_image=$SAVE_IMAGES_BOOL" \
    test.save_virtual_video=false \
    test.render_context=false \
    test.using_target_align=false \
    "test.using_refinement=$refinement" \
    "${extra[@]}" \
    hydra.output_subdir=null
}

SAVE_IMAGES_BOOL=false
[[ "$SAVE_IMAGES" == 0 ]] || SAVE_IMAGES_BOOL=true
run_case depthsplat
run_case generated-only
run_case gscompleter
python tools/summarize_heldout_views.py \
  --baseline "$OUTPUT_ROOT/depthsplat" \
  --generated-only "$OUTPUT_ROOT/generated-only" \
  --ours "$OUTPUT_ROOT/gscompleter" \
  --output "$OUTPUT_ROOT" \
  --index "$HELDOUT_INDEX" \
  --limit "${LIMIT:-0}"
