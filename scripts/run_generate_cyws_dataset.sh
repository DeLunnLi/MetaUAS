#!/usr/bin/env bash
set -euo pipefail

# ========= Paths =========
DATA_DIR="${DATA_DIR:-/path/to/coco}"
SPLIT="${SPLIT:-train2017}"
OUT_CYWS="${OUT_CYWS:-/path/to/coco-inpainted/train}"

LAMA_REPO_DIR="${LAMA_REPO_DIR:-/path/to/lama}"
LAMA_MODEL_PATH="${LAMA_MODEL_PATH:-${LAMA_REPO_DIR}/big-lama}"
LAMA_CHECKPOINT="${LAMA_CHECKPOINT:-best.ckpt}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# ========= Multi-GPU Workers =========
# 4x A100-80GB: 4 workers/GPU = 16 parallel in-process LaMa-refine workers (~16 GB/GPU)
GPU_IDS="${GPU_IDS:-0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

# ========= Generation Strategy (High-Fidelity Multi-Instance CYWS) =========
SEED="${SEED:-42}"
TARGET_IMAGES="${TARGET_IMAGES:-62000}"        # ~60K-65K unique COCO images (aligned with MetaUAS paper)
TARGET_VARIANTS="${TARGET_VARIANTS:-0}"        # 0 = controlled by TARGET_IMAGES
MAX_IMAGES="${MAX_IMAGES:-0}"                  # 0 = scan all COCO train2017 images
PRIORITIZE_MULTI_INSTANCE="${PRIORITIZE_MULTI_INSTANCE:-1}"
MIN_INSTANCES="${MIN_INSTANCES:-1}"            # Set 2 to strictly drop K=1 images; 1 with PRIORITIZE=1 puts all K>=2 first
MAX_INSTANCES="${MAX_INSTANCES:-4}"            # Up to 4 spatially disjoint instances
VARIANTS_PER_IMAGE="${VARIANTS_PER_IMAGE:-3}"  # K>=2 -> 3 variants -> 6 unordered / 12 directed pairs (50% inpaint<->inpaint)
MAX_MASK_AREA_RATIO="${MAX_MASK_AREA_RATIO:-0.70}"
MIN_INST_GAP_PX="${MIN_INST_GAP_PX:-5}"
MASK_DILATE_KERNEL="${MASK_DILATE_KERNEL:-9}"  # Tight protected dilation (was 13)
FEATHER_PX="${FEATHER_PX:-2}"                  # Protected 2px soft-alpha feathering; 100% bit-exact original bg outside
CYWS_TRAIN_RATE="${CYWS_TRAIN_RATE:-0.95}"

# ========= Big-LaMa Multi-Scale Refinement =========
REFINE="${REFINE:-1}"
REFINE_ITERS="${REFINE_ITERS:-6}"
REFINE_LR="${REFINE_LR:-0.002}"
REFINE_MIN_SIDE="${REFINE_MIN_SIDE:-256}"      # 256 activates true 2-scale refinement on 640x480 COCO
REFINE_MAX_SCALES="${REFINE_MAX_SCALES:-2}"
REFINE_PX_BUDGET="${REFINE_PX_BUDGET:-1800000}"

# ========= Stage-1 Pre-Inpaint Geometry Filter (includes high-fidelity small instances) =========
MIN_INST_AREA_PX="${MIN_INST_AREA_PX:-200}"
MIN_INST_AREA_RATIO="${MIN_INST_AREA_RATIO:-0.002}"
MAX_INST_AREA_RATIO="${MAX_INST_AREA_RATIO:-0.35}"
MAX_BORDER_TOUCH="${MAX_BORDER_TOUCH:-0.20}"
MIN_SOLIDITY="${MIN_SOLIDITY:-0.45}"
MAX_CONNECTED_COMPONENTS="${MAX_CONNECTED_COMPONENTS:-3}"

# ========= Stage-2 Post-Inpaint High-Fidelity Quality Gate =========
DISABLE_QUALITY_CHECK="${DISABLE_QUALITY_CHECK:-0}"
MIN_QUALITY_SCORE="${MIN_QUALITY_SCORE:-85.0}"
MIN_IN_DELTA="${MIN_IN_DELTA:-24.0}"
MIN_CHANGED_FRAC="${MIN_CHANGED_FRAC:-0.72}"
MAX_SEAM_COLOR_DIFF="${MAX_SEAM_COLOR_DIFF:-17.0}"
MAX_LEAK_RATIO="${MAX_LEAK_RATIO:-0.28}"
MIN_BLUR_RATIO="${MIN_BLUR_RATIO:-0.42}"
MAX_SEAM_GRAD_RATIO="${MAX_SEAM_GRAD_RATIO:-1.35}"
MAX_RETAINED_DELTA="${MAX_RETAINED_DELTA:-6.0}"

# ========= Run Flags =========
RESUME="${RESUME:-0}"
RESET="${RESET:-0}"
SAVE_QUALITY_JSONL="${SAVE_QUALITY_JSONL:-1}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$SCRIPT_DIR")"
cd "$REPO"

if [[ ! -d "${DATA_DIR}/${SPLIT}" ]]; then
  echo "[error] COCO image dir not found: ${DATA_DIR}/${SPLIT}" >&2
  exit 1
fi
if [[ ! -f "${DATA_DIR}/annotations/instances_${SPLIT}.json" ]]; then
  echo "[error] COCO annotation not found: ${DATA_DIR}/annotations/instances_${SPLIT}.json" >&2
  exit 1
fi
if [[ ! -d "${LAMA_REPO_DIR}" || ! -d "${LAMA_MODEL_PATH}" ]]; then
  echo "[error] LaMa repo or model not found: ${LAMA_REPO_DIR} / ${LAMA_MODEL_PATH}" >&2
  exit 1
fi

CMD=(
  "$PYTHON_BIN" dataset/pre_process_coco.py
  --data-dir "$DATA_DIR"
  --split "$SPLIT"
  --cyws-root "$OUT_CYWS"
  --lama-repo-dir "$LAMA_REPO_DIR"
  --lama-model-path "$LAMA_MODEL_PATH"
  --lama-checkpoint "$LAMA_CHECKPOINT"
  --gpu-ids "$GPU_IDS"
  --seed "$SEED"
  --target-images "$TARGET_IMAGES"
  --target-variants "$TARGET_VARIANTS"
  --max-images "$MAX_IMAGES"
  --min-instances "$MIN_INSTANCES"
  --max-instances "$MAX_INSTANCES"
  --cyws-variants-per-image "$VARIANTS_PER_IMAGE"
  --max-mask-area-ratio "$MAX_MASK_AREA_RATIO"
  --min-inst-gap-px "$MIN_INST_GAP_PX"
  --mask-dilate-kernel "$MASK_DILATE_KERNEL"
  --feather-px "$FEATHER_PX"
  --refine-iters "$REFINE_ITERS"
  --refine-lr "$REFINE_LR"
  --refine-min-side "$REFINE_MIN_SIDE"
  --refine-max-scales "$REFINE_MAX_SCALES"
  --refine-px-budget "$REFINE_PX_BUDGET"
  --cyws-train-rate "$CYWS_TRAIN_RATE"
  --min-inst-area-px "$MIN_INST_AREA_PX"
  --min-inst-area-ratio "$MIN_INST_AREA_RATIO"
  --max-inst-area-ratio "$MAX_INST_AREA_RATIO"
  --max-border-touch "$MAX_BORDER_TOUCH"
  --min-solidity "$MIN_SOLIDITY"
  --max-connected-components "$MAX_CONNECTED_COMPONENTS"
  --min-quality-score "$MIN_QUALITY_SCORE"
  --min-in-delta "$MIN_IN_DELTA"
  --min-changed-frac "$MIN_CHANGED_FRAC"
  --max-seam-color-diff "$MAX_SEAM_COLOR_DIFF"
  --max-leak-ratio "$MAX_LEAK_RATIO"
  --min-blur-ratio "$MIN_BLUR_RATIO"
  --max-seam-grad-ratio "$MAX_SEAM_GRAD_RATIO"
  --max-retained-delta "$MAX_RETAINED_DELTA"
)

if [[ "$REFINE" == "1" ]]; then
  CMD+=(--refine)
fi
if [[ "$PRIORITIZE_MULTI_INSTANCE" == "1" ]]; then
  CMD+=(--prioritize-multi-instance)
fi
if [[ "$DISABLE_QUALITY_CHECK" == "1" ]]; then
  CMD+=(--disable-quality-check)
fi
if [[ "$SAVE_QUALITY_JSONL" == "1" ]]; then
  CMD+=(--save-quality-jsonl)
fi
if [[ "$RESUME" == "1" ]]; then
  CMD+=(--resume)
fi
if [[ "$RESET" == "1" ]]; then
  CMD+=(--reset)
fi

echo "[run] ${CMD[*]}"
"${CMD[@]}"
