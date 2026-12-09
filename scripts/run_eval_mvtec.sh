#!/usr/bin/env bash
set -euo pipefail

# ========= Config =========
CKPT_256="${CKPT_256:-checkpoints/metauas-256.pth}"
CKPT_512="${CKPT_512:-checkpoints/metauas-512.pth}"
MVTEC_ROOT="${MVTEC_ROOT:-~/datasets/mvtec_ad}"
VISA_ROOT="${VISA_ROOT:-~/datasets/visa}"
GOODSAD_ROOT="${GOODSAD_ROOT:-~/datasets/GoodsAD}"
BATCH="${BATCH:-64}"
DEVICE="${DEVICE:-cuda:0}"
SEEDS="${SEEDS:-1,3,5,7,9}"

# ========= Execution =========
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$SCRIPT_DIR")"
cd "$REPO"

echo "=== MVTec AD @ 256x256 (MetaUAS: oneprompt, 5-seed avg) ==="
python "${REPO}/eval/eval_mvtec.py" \
  --dataset mvtec --mode oneprompt \
  --checkpoint "$CKPT_256" \
  --data-root "$MVTEC_ROOT" \
  --target-size 256 \
  --batch-size "$BATCH" \
  --device "$DEVICE" \
  --oneprompt-dir "${REPO}/eval/MVTec-AD" \
  --oneprompt-seeds "$SEEDS"

echo ""
echo "=== MVTec AD @ 256x256 (MetaUAS*: top-1 matched prompt) ==="
python "${REPO}/eval/eval_mvtec.py" \
  --dataset mvtec --mode topk \
  --checkpoint "$CKPT_256" \
  --data-root "$MVTEC_ROOT" \
  --target-size 256 \
  --batch-size "$BATCH" \
  --device "$DEVICE" \
  --topk-json "${REPO}/eval/MVTec-AD/test-train-top10pair-eb4.json" \
  --top-k 1

echo ""
echo "=== VisA @ 512x512 (MetaUAS: oneprompt, 5-seed avg) ==="
python "${REPO}/eval/eval_mvtec.py" \
  --dataset visa --mode oneprompt \
  --checkpoint "$CKPT_512" \
  --data-root "$VISA_ROOT" \
  --target-size 512 \
  --batch-size "$BATCH" \
  --device "$DEVICE" \
  --oneprompt-dir "${REPO}/eval/VisA-AD" \
  --oneprompt-seeds "$SEEDS"

echo ""
echo "=== VisA @ 512x512 (MetaUAS*: top-1 matched prompt) ==="
python "${REPO}/eval/eval_mvtec.py" \
  --dataset visa --mode topk \
  --checkpoint "$CKPT_512" \
  --data-root "$VISA_ROOT" \
  --target-size 512 \
  --batch-size "$BATCH" \
  --device "$DEVICE" \
  --topk-json "${REPO}/eval/VisA-AD/test-train-top10pair-eb4.json" \
  --top-k 1

if [[ -d "$GOODSAD_ROOT" ]]; then
  echo ""
  echo "=== GoodsAD @ 512x512 (MetaUAS: oneprompt, 5-seed avg) ==="
  python "${REPO}/eval/eval_mvtec.py" \
    --dataset goodsad --mode oneprompt \
    --checkpoint "$CKPT_512" \
    --data-root "$GOODSAD_ROOT" \
    --target-size 512 \
    --batch-size "$BATCH" \
    --device "$DEVICE" \
    --oneprompt-dir "${REPO}/eval/GoodsAD" \
    --oneprompt-seeds "$SEEDS"

  echo ""
  echo "=== GoodsAD @ 512x512 (MetaUAS*: top-1 matched prompt) ==="
  python "${REPO}/eval/eval_mvtec.py" \
    --dataset goodsad --mode topk \
    --checkpoint "$CKPT_512" \
    --data-root "$GOODSAD_ROOT" \
    --target-size 512 \
    --batch-size "$BATCH" \
    --device "$DEVICE" \
    --topk-json "${REPO}/eval/GoodsAD/test-train-top10pair-eb4.json" \
    --top-k 1
fi
