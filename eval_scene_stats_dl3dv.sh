#!/usr/bin/env bash
# Table III: fixed DL3DV n=10, two contexts and one original target per scene.
# Run from either directory in the environment for the selected backbone.
# MODE=paired: existing per_target.csv; MODE=png: saved renders and GT.
# Default MODE=infer: rerun baseline and GSCompleter, then score their float CSVs.
# MODE=float: reuse existing per_scene_metrics.csv files.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INDEX="$ROOT/assets/evaluation_index_extrapolation/dl3dv/dl3dv_ctx2_tgt1_n10.json"
VERIFY="$ROOT/tools/verify_dl3dv_scene_stats.py"
MODE="${MODE:-infer}"
BACKBONE="${BACKBONE:-depthsplat}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"

case "${BACKBONE,,}" in
  depthsplat)
    cd "$ROOT"
    name=DepthSplat
    CHECKPOINT="${CHECKPOINT:-pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth}"
    DATA_ROOT="${DATA_ROOT:-datasets/dl3dv}"
    encoder=(model.encoder.upsample_factor=4 model.encoder.lowest_feature_resolution=8)
    ;;
  volsplat)
    cd "${VOL_ROOT:-$ROOT/../GSCompleter-VolSplat}"
    name=VolSplat
    CHECKPOINT="${CHECKPOINT:-${VOLSPLAT_RE10K_WEIGHTS:-models/volsplat-re10k-256x256.ckpt}}"
    DATA_ROOT="${DATA_ROOT:-${VOLSPLAT_DL3DV_ROOT:-datasets/dl3dv}}"
    encoder=(model.encoder.upsample_factor=2 model.encoder.lowest_feature_resolution=4 trainer.num_nodes=1)
    ;;
  *) echo "BACKBONE must be depthsplat or volsplat" >&2; exit 2 ;;
esac

RUN_DIR="${RUN_DIR:-$PWD/outputs-12-19/table_III_check/${MODE}_$(date +%Y%m%d_%H%M%S)}"
[[ -f "$INDEX" ]] || { echo "Missing index: $INDEX" >&2; exit 1; }
[[ ! -e "$RUN_DIR" ]] || { echo "Use a new RUN_DIR: $RUN_DIR" >&2; exit 1; }
echo "Table III | $name | $MODE | $RUN_DIR"
verify=(python "$VERIFY" --index "$INDEX" --backbone "$name")

infer() {
  local tag="$1" flag="$2"
  local extra=()
  if [[ "$name" == DepthSplat ]]; then
    extra=("test.using_gscompleter=$flag" test.using_target_align=false
           test.save_virtual_video=false test.angle_deg=45.0 test.hole_mask_threshold=0.5
           test.dilation_radius=3 test.depth_noise_std=0.0)
  fi
  echo "===== $name: $tag ====="
  python -m src.infer +experiment=dl3dv mode=test \
    "dataset.roots=[$DATA_ROOT]" dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=2 "dataset.view_sampler.index_path=$INDEX" \
    model.encoder.num_scales=2 "${encoder[@]}" model.encoder.monodepth_vit_type=vitb \
    "checkpointing.pretrained_model=$CHECKPOINT" "output_dir=$RUN_DIR/$tag" \
    test.compute_scores=true test.save_scene_metrics=true \
    test.save_image=true test.save_gt_image=true test.render_context=false \
    "test.using_refinement=$flag" "test.using_stereo_anchor=$flag" \
    "test.using_depth_alignment=$flag" "test.using_rc_register=$flag" \
    "test.using_mv_refinement=$flag" "${extra[@]}" hydra.output_subdir=null \
    "hydra.run.dir=$RUN_DIR/$tag" hydra.job.chdir=false
}

case "$MODE" in
  paired)
    if [[ "$name" == DepthSplat ]]; then
      PAIRED_ROOT="${PAIRED_ROOT:-outputs/paired_stats_dl3dv}"
    else
      PAIRED_ROOT="${PAIRED_ROOT:-outputs/paired_stats_dl3dv_volsplat}"
    fi
    [[ -f "$PAIRED_ROOT/per_target.csv" ]] || {
      echo "Missing $PAIRED_ROOT/per_target.csv (working directory: $PWD). Set PAIRED_ROOT or use MODE=png/infer." >&2
      exit 1
    }
    "${verify[@]}" --source paired --paired "$PAIRED_ROOT" --output "$RUN_DIR/stats"
    exit 0
    ;;
  infer)
    [[ -d "$DATA_ROOT" ]] || { echo "Missing DATA_ROOT: $DATA_ROOT" >&2; exit 1; }
    [[ -f "$CHECKPOINT" ]] || { echo "Missing CHECKPOINT: $CHECKPOINT" >&2; exit 1; }
    python "$VERIFY" --help >/dev/null
    unset RUNTIME_LIMIT RUNTIME_WARMUP
    infer baseline false
    infer gscompleter true
    BASELINE_ROOT="$RUN_DIR/baseline"
    OURS_ROOT="$RUN_DIR/gscompleter"
    source_type=float
    ;;
  png|float)
    if [[ "$name" == DepthSplat ]]; then
      old=outputs-5-14/ablation_study-3
      split=dl3dv_ctx2_tgt1_n10_w_dilation
      BASELINE_ROOT="${BASELINE_ROOT:-$old/baseline/$split}"
      OURS_ROOT="${OURS_ROOT:-$old/gscompleter/$split}"
    else
      BASELINE_ROOT="${BASELINE_ROOT:-outputs/volsplat-re10k-dl3dv-baseline}"
      OURS_ROOT="${OURS_ROOT:-outputs/volsplat-re10k-dl3dv-ours}"
    fi
    source_type="$MODE"
    ;;
  *) echo "MODE must be paired, png, float or infer" >&2; exit 2 ;;
esac

inputs=(--baseline "$BASELINE_ROOT" --ours "$OURS_ROOT" --device "${DEVICE:-cuda}")
"${verify[@]}" --source "$source_type" "${inputs[@]}" --output "$RUN_DIR/stats"
if [[ "$MODE" == infer && "${RECHECK_PNG:-0}" == 1 ]]; then
  "${verify[@]}" --source png "${inputs[@]}" --output "$RUN_DIR/stats_png"
fi
