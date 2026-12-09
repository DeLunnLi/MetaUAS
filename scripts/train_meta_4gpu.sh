#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"
MASTER_PORT="${MASTER_PORT:-29531}"
NPROC="${NPROC:-4}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$SCRIPT_DIR")"
CI_ROOT="${CI_ROOT:-/path/to/coco-inpainted/train}"
COCO_IMG="${COCO_IMG:-/path/to/coco/train2017}"
COCO_META="${COCO_META:-${CI_ROOT}/metadata}"
DTD="${DTD:-/path/to/dtd/images}"
MVTEC_ROOT="${MVTEC_ROOT:-/path/to/mvtec_ad}"

# Minimal Paper-Aligned Recipe (arXiv:2505.09265: 30 epochs, global BS=128, AdamW lr=1e-4, wd=5e-4, pure BCELoss)
META_STRATEGY="${META_STRATEGY:-reptile}"
TARGET_SIZE="${TARGET_SIZE:-256}"
if [[ "$TARGET_SIZE" -ge 512 ]]; then
  PRE_AFFINE_SIZE="${PRE_AFFINE_SIZE:-576}"
  WORKERS="${WORKERS:-3}"
  MVTEC_BATCH="${MVTEC_BATCH:-64}"
else
  PRE_AFFINE_SIZE="${PRE_AFFINE_SIZE:-448}"
  WORKERS="${WORKERS:-12}"
  MVTEC_BATCH="${MVTEC_BATCH:-128}"
fi

EPOCHS="${EPOCHS:-30}"
BATCH_SIZE="${BATCH_SIZE:-32}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
FEAT_DROP_P="${FEAT_DROP_P:-0.10}"
NORMAL_QUERY_WEIGHT="${NORMAL_QUERY_WEIGHT:-0.05}"

CKPT_DIR="${CKPT_DIR:-${REPO}/checkpoints/metauas_${META_STRATEGY}_${TARGET_SIZE}}"
mkdir -p "$CKPT_DIR"

cd "$REPO"
export PYTHONPATH="${REPO}${PYTHONPATH:+:$PYTHONPATH}"

CMD=(
  "$TORCHRUN_BIN"
  --nproc_per_node="$NPROC"
  --master_port="$MASTER_PORT"
  train/train_meta_episodic.py
  --coco-inpainted-root "$CI_ROOT"
  --coco-inpainted-dtd-root "$DTD"
  --coco-inpainted-coco-images "$COCO_IMG"
  --coco-inpainted-coco-metadata "$COCO_META"
  --meta-strategy "$META_STRATEGY"
  --target-size "$TARGET_SIZE"
  --pre-affine-size "$PRE_AFFINE_SIZE"
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  --grad-accum-steps "$GRAD_ACCUM_STEPS"
  --feat-drop-p "$FEAT_DROP_P"
  --normal-query-weight "$NORMAL_QUERY_WEIGHT"
  --num-workers "$WORKERS"
  --val-each-epoch
  --best-path "${CKPT_DIR}/best_model_change_pairs.pth"
)

if [[ -d "$MVTEC_ROOT" ]]; then
  CMD+=(
    --mvtec-eval-each-epoch
    --mvtec-root "$MVTEC_ROOT"
    --mvtec-oneprompt-dir "${REPO}/eval/MVTec-AD"
    --mvtec-oneprompt-seeds "1,2,3,5"
    --mvtec-batch-size "$MVTEC_BATCH"
    --best-mvtec-path "${CKPT_DIR}/best_model_mvtec_auc.pth"
  )
fi

echo "[MetaUAS] ${CMD[*]}"
"${CMD[@]}"
