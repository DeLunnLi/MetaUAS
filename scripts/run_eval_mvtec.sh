#!/usr/bin/env bash
set -euo pipefail

# ========= Config =========
# Match checkpoint resolution strictly to evaluation resolution (256 or 512)
TARGET_SIZE="${TARGET_SIZE:-256}"
if [[ "$TARGET_SIZE" -ge 512 ]]; then
  CKPT="${CKPT:-checkpoints/metauas-512.pth}"
else
  CKPT="${CKPT:-checkpoints/metauas-256.pth}"
fi
MVTEC_ROOT="${MVTEC_ROOT:-~/datasets/mvtec_ad}"
VISA_ROOT="${VISA_ROOT:-~/datasets/visa}"
GOODSAD_ROOT="${GOODSAD_ROOT:-~/datasets/GoodsAD}"
REALIAD_ROOT="${REALIAD_ROOT:-~/datasets/realiad}"
REALIAD_META="${REALIAD_META:-}"
BATCH="${BATCH:-64}"
DEVICE="${DEVICE:-cuda:0}"
SEEDS="${SEEDS:-1,3,5,7,9}"

# ========= Execution =========
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$SCRIPT_DIR")"
cd "$REPO"

if [[ -d "$MVTEC_ROOT" ]]; then
  echo "=== MVTec AD @ ${TARGET_SIZE}x${TARGET_SIZE} (MetaUAS: oneprompt, 5-seed avg) ==="
  python "${REPO}/eval/eval_mvtec.py" \
    --dataset mvtec --mode oneprompt \
    --checkpoint "$CKPT" \
    --data-root "$MVTEC_ROOT" \
    --target-size "$TARGET_SIZE" \
    --batch-size "$BATCH" \
    --device "$DEVICE" \
    --oneprompt-dir "${REPO}/eval/MVTec-AD" \
    --oneprompt-seeds "$SEEDS"

  echo ""
  echo "=== MVTec AD @ ${TARGET_SIZE}x${TARGET_SIZE} (MetaUAS*: top-1 matched prompt) ==="
  python "${REPO}/eval/eval_mvtec.py" \
    --dataset mvtec --mode topk \
    --checkpoint "$CKPT" \
    --data-root "$MVTEC_ROOT" \
    --target-size "$TARGET_SIZE" \
    --batch-size "$BATCH" \
    --device "$DEVICE" \
    --topk-json "${REPO}/eval/MVTec-AD/test-train-top10pair-eb4.json" \
    --top-k 1
fi

if [[ -d "$VISA_ROOT" ]]; then
  echo ""
  echo "=== VisA @ ${TARGET_SIZE}x${TARGET_SIZE} (MetaUAS: oneprompt, 5-seed avg) ==="
  python "${REPO}/eval/eval_mvtec.py" \
    --dataset visa --mode oneprompt \
    --checkpoint "$CKPT" \
    --data-root "$VISA_ROOT" \
    --target-size "$TARGET_SIZE" \
    --batch-size "$BATCH" \
    --device "$DEVICE" \
    --oneprompt-dir "${REPO}/eval/VisA-AD" \
    --oneprompt-seeds "$SEEDS"

  echo ""
  echo "=== VisA @ ${TARGET_SIZE}x${TARGET_SIZE} (MetaUAS*: top-1 matched prompt) ==="
  python "${REPO}/eval/eval_mvtec.py" \
    --dataset visa --mode topk \
    --checkpoint "$CKPT" \
    --data-root "$VISA_ROOT" \
    --target-size "$TARGET_SIZE" \
    --batch-size "$BATCH" \
    --device "$DEVICE" \
    --topk-json "${REPO}/eval/VisA-AD/test-train-top10pair-eb4.json" \
    --top-k 1
fi

if [[ -d "$GOODSAD_ROOT" ]]; then
  echo ""
  echo "=== GoodsAD @ ${TARGET_SIZE}x${TARGET_SIZE} (MetaUAS: oneprompt, 5-seed avg) ==="
  python "${REPO}/eval/eval_mvtec.py" \
    --dataset goodsad --mode oneprompt \
    --checkpoint "$CKPT" \
    --data-root "$GOODSAD_ROOT" \
    --target-size "$TARGET_SIZE" \
    --batch-size "$BATCH" \
    --device "$DEVICE" \
    --oneprompt-dir "${REPO}/eval/GoodsAD" \
    --oneprompt-seeds "$SEEDS"

  echo ""
  echo "=== GoodsAD @ ${TARGET_SIZE}x${TARGET_SIZE} (MetaUAS*: top-1 matched prompt) ==="
  python "${REPO}/eval/eval_mvtec.py" \
    --dataset goodsad --mode topk \
    --checkpoint "$CKPT" \
    --data-root "$GOODSAD_ROOT" \
    --target-size "$TARGET_SIZE" \
    --batch-size "$BATCH" \
    --device "$DEVICE" \
    --topk-json "${REPO}/eval/GoodsAD/test-train-top10pair-eb4.json" \
    --top-k 1
fi

if [[ -d "$REALIAD_ROOT" ]]; then
  echo ""
  echo "=== Real-IAD @ ${TARGET_SIZE}x${TARGET_SIZE} (MetaUAS: oneprompt, 5-seed avg) ==="
  REALIAD_CMD=(
    python "${REPO}/eval/eval_mvtec.py"
    --dataset realiad --mode oneprompt
    --checkpoint "$CKPT"
    --data-root "$REALIAD_ROOT"
    --target-size "$TARGET_SIZE"
    --batch-size "$BATCH"
    --device "$DEVICE"
    --oneprompt-seeds "$SEEDS"
  )
  if [[ -n "$REALIAD_META" ]]; then
    REALIAD_CMD+=(--realiad-meta "$REALIAD_META")
  fi
  "${REALIAD_CMD[@]}"
fi
