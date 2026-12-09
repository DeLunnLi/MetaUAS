#!/usr/bin/env python3
"""
COCO multi-instance LaMa inpainting + two-stage quality inspection pipeline.

Exports a CYWS & MetaUAS-compatible `coco-inpainted` dataset:
  <cyws_root>/
    images_and_masks/
      <idx>.png                 # original COCO image
      <idx>_mask<bitmap>.png    # exact (undilated) GT binary change mask
    inpainted/
      <idx>_mask<bitmap>.png    # LaMa inpainted image (dilated with retained-instance protection)
    metadata/
      <idx>.npy                 # 1D object array of selected COCO annotations (aligned to bitmap)
    data_split.pkl              # {"train": [...], "val": [...]} over valid images only
    list_of_indices.npy         # int64 array of valid COCO image IDs
    summary.json                # generation & quality-filtering statistics

Key rules (aligned with CYWS + MetaUAS):
  1. Stage-1 pre-inpaint geometry filter (`dataset/inpaint_quality.py`):
     Filters out crowd/RLE annotations, tiny/huge masks, border-truncated cutouts,
     fragmented masks, and low-solidity shapes before spending GPU time.
  2. Spatially disjoint multi-instance selection (with safety gap):
     Selects up to K (`--max-instances`, default 3) non-overlapping instances so
     removing instance A never corrupts retained instance B, and MetaUAS pixel XOR
     matches CYWS bitmap XOR with 100% exactness.
  3. Structured MSB-first CYWS bitmaps:
     - K=1: [1]
     - K=2: [1(01), 2(10), 3(11)] -> erase B only, erase A only, erase both
     - K=3: [2(010), 4(100), 6(110), 7(111)] (or up to 7 subsets if configured)
  4. Protected mask dilation for LaMa:
     Dilates the erasure mask to eliminate boundary ghosting while subtracting
     retained instances; saves the exact undilated GT mask for training.
  5. Stage-2 post-inpaint quality gate (`dataset/inpaint_quality.py`):
     Evaluates each LaMa output in memory (Lab deltaE, changed fraction per instance,
     seam color continuity, outside leakage, blur ratio, boundary gradient halo,
     retained-instance integrity). Failed variants are dropped before disk write,
     and surviving bitmaps + metadata are compacted so every saved file is clean
     and 100% bitmap-consistent.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
import io
import json
import math
import os
import pickle
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import yaml
from pycocotools.coco import COCO

from dataset.inpaint_quality import (
    QualityConfig,
    VariantQualityReport,
    check_instance_geometry,
    evaluate_inpaint_variant,
    is_valid_polygon_segmentation,
)


def _safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _atomic_imwrite_png(path: Path, img: np.ndarray) -> None:
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.png"
    ok = cv2.imwrite(str(tmp), img)
    if not ok:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise RuntimeError(f"cv2.imwrite failed: {path}")
    os.replace(tmp, path)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.parent / f".{path.stem}.tmp.{os.getpid()}.npy"
    np.save(str(tmp), arr)
    os.replace(tmp, path)


@dataclass
class SelectedInstance:
    ann: dict
    mask: np.ndarray  # bool (H, W)
    area_px: int
    area_ratio: float


def select_instances_for_image(
    *,
    coco: COCO,
    img_id: int,
    h: int,
    w: int,
    max_instances: int,
    min_inst_gap_px: int,
    qcfg: QualityConfig,
    rng: random.Random,
    geom_reject_counts: Optional[Dict[str, int]] = None,
) -> List[SelectedInstance]:
    """Stage-1 filter: select up to `max_instances` clean, spatially disjoint instances."""
    ann_ids = coco.getAnnIds(imgIds=img_id)
    if not ann_ids:
        return []
    anns = coco.loadAnns(ann_ids)
    img_area = float(h * w)
    if img_area <= 0:
        return []

    candidates: List[SelectedInstance] = []
    for a in anns:
        if a.get("iscrowd", 0):
            if geom_reject_counts is not None:
                geom_reject_counts["iscrowd"] = geom_reject_counts.get("iscrowd", 0) + 1
            continue
        if not is_valid_polygon_segmentation(a.get("segmentation")):
            if geom_reject_counts is not None:
                geom_reject_counts["invalid_poly"] = geom_reject_counts.get("invalid_poly", 0) + 1
            continue

        # Fast area pre-check before rasterizing polygon mask
        ann_area = float(a.get("area", 0.0))
        if ann_area < qcfg.min_inst_area_px * 0.5:
            if geom_reject_counts is not None:
                geom_reject_counts["too_small_px"] = geom_reject_counts.get("too_small_px", 0) + 1
            continue
        approx_ratio = ann_area / img_area
        if approx_ratio < qcfg.min_inst_area_ratio * 0.5 or approx_ratio > qcfg.max_inst_area_ratio * 1.25:
            if geom_reject_counts is not None:
                key = "too_small_ratio" if approx_ratio < qcfg.min_inst_area_ratio * 0.5 else "too_large_ratio"
                geom_reject_counts[key] = geom_reject_counts.get(key, 0) + 1
            continue

        m = coco.annToMask(a).astype(bool)
        if m.shape != (h, w):
            continue
        rep = check_instance_geometry(m, qcfg)
        if not rep.passed:
            if geom_reject_counts is not None:
                geom_reject_counts[rep.reason] = geom_reject_counts.get(rep.reason, 0) + 1
            continue
        candidates.append(
            SelectedInstance(ann=a, mask=m, area_px=rep.area_px, area_ratio=rep.area_ratio)
        )

    if not candidates:
        return []

    # Area-weighted randomized priority: prefers prominent objects while preserving diversity
    candidates.sort(
        key=lambda inst: (math.sqrt(inst.area_px) * rng.uniform(0.5, 1.5)),
        reverse=True,
    )

    gap_kernel = (
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (min_inst_gap_px * 2 + 1, min_inst_gap_px * 2 + 1)
        )
        if min_inst_gap_px > 0
        else None
    )

    selected: List[SelectedInstance] = []
    guard_masks: List[np.ndarray] = []
    for cand in candidates:
        if any(np.any(cand.mask & gm) for gm in guard_masks):
            continue
        selected.append(cand)
        if gap_kernel is not None:
            guard_masks.append(cv2.dilate(cand.mask.astype(np.uint8), gap_kernel) > 0)
        else:
            guard_masks.append(cand.mask)
        if len(selected) >= max_instances:
            break

    return selected


def compact_instances_and_bitmaps(
    instances: Sequence[SelectedInstance],
    bitmaps: Sequence[int],
) -> Tuple[List[SelectedInstance], List[Tuple[int, int]]]:
    """
    Prune instances unused by any surviving bitmap and remap old_bitmap -> new_bitmap.

    Returns:
        kept_instances: pruned list of SelectedInstance
        remapped_pairs: list of (old_bitmap, new_bitmap) sorted by new_bitmap
    """
    k = len(instances)
    if k == 0 or not bitmaps:
        return [], []

    used_indices = [
        i for i in range(k) if any(bm & (1 << (k - 1 - i)) for bm in bitmaps)
    ]
    if not used_indices:
        return [], []

    new_k = len(used_indices)
    kept = [instances[i] for i in used_indices]
    remapped: List[Tuple[int, int]] = []
    seen_new: Set[int] = set()
    for old_bm in bitmaps:
        new_bm = 0
        for new_i, old_i in enumerate(used_indices):
            if old_bm & (1 << (k - 1 - old_i)):
                new_bm |= 1 << (new_k - 1 - new_i)
        if new_bm > 0 and new_bm not in seen_new:
            seen_new.add(new_bm)
            remapped.append((old_bm, new_bm))
    remapped.sort(key=lambda pair: pair[1])
    return kept, remapped


def build_structured_bitmaps(
    selected: Sequence[SelectedInstance],
    *,
    max_mask_area_ratio: float,
    max_variants_per_image: int,
) -> Tuple[List[SelectedInstance], List[int]]:
    """
    Construct structured CYWS MSB-first erasure bitmaps:
      - K=1: [0b1]
      - K=2: [0b10, 0b01, 0b11] (erase A, erase B, erase both)
      - K=3: [0b100, 0b010, 0b110, 0b111, ...] (single/double/all combinations)
    """
    k = len(selected)
    if k == 0 or max_variants_per_image <= 0:
        return [], []

    def subset_valid(bm: int) -> bool:
        total_ratio = 0.0
        for i in range(k):
            if bm & (1 << (k - 1 - i)):
                total_ratio += selected[i].area_ratio
        return 0.0 < total_ratio <= max_mask_area_ratio

    if k == 1:
        ordered = [0b1]
    elif k == 2:
        ordered = [0b10, 0b01, 0b11]
    elif k == 3:
        if max_variants_per_image >= 7:
            ordered = [0b100, 0b010, 0b001, 0b110, 0b101, 0b011, 0b111]
        else:
            ordered = [0b100, 0b010, 0b110, 0b111, 0b001, 0b101, 0b011]
    else:
        ordered = []
        for i in range(k):
            ordered.append(1 << (k - 1 - i))
        for i in range(k):
            for j in range(i + 1, k):
                ordered.append((1 << (k - 1 - i)) | (1 << (k - 1 - j)))
        ordered.append((1 << k) - 1)

    valid_bitmaps: List[int] = []
    for bm in ordered:
        if subset_valid(bm):
            valid_bitmaps.append(bm)
            if len(valid_bitmaps) >= max_variants_per_image:
                break

    kept, remapped = compact_instances_and_bitmaps(selected, valid_bitmaps)
    return kept, [new_bm for _, new_bm in remapped]


def make_gt_and_lama_masks(
    instances: Sequence[SelectedInstance],
    bitmap: int,
    h: int,
    w: int,
    dilate_kernel_size: int,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
    """
    Build masks for one bitmap variant:
      - gt_mask_u8: (H, W) uint8 {0, 255} exact union of erased instances
      - lama_mask_bool: (H, W) bool dilated mask with retained instances protected
      - erased_masks: list of individual bool masks erased in this bitmap
      - retained_mask: union bool mask of retained instances
    """
    k = len(instances)
    erased = np.zeros((h, w), dtype=bool)
    retained = np.zeros((h, w), dtype=bool)
    erased_masks: List[np.ndarray] = []
    for i, inst in enumerate(instances):
        if bitmap & (1 << (k - 1 - i)):
            erased |= inst.mask
            erased_masks.append(inst.mask)
        else:
            retained |= inst.mask

    gt_mask_u8 = np.where(erased, 255, 0).astype(np.uint8)

    if dilate_kernel_size > 1:
        ksize = dilate_kernel_size if (dilate_kernel_size % 2 == 1) else (dilate_kernel_size + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        dilated = cv2.dilate(gt_mask_u8, kernel) > 0
        lama_mask_bool = (dilated & (~retained)) | erased
    else:
        lama_mask_bool = erased

    return gt_mask_u8, lama_mask_bool, erased_masks, retained


def composite_inpaint_protected(
    orig_bgr: np.ndarray,
    pred_bgr: np.ndarray,
    gt_mask_u8: np.ndarray,
    retained_mask_bool: np.ndarray,
    feather_px: int = 3,
) -> np.ndarray:
    """
    High-fidelity protected compositing:
      - Inside exact GT mask: 100% LaMa output
      - Outside GT mask within tight feather_px ring (excluding retained instances): smooth Gaussian blend
      - Everywhere outside feather ring & on retained instances: 100% bit-exact original RGB
    Eliminates outside-mask LaMa leakage and background drift while keeping seamless edges.
    """
    if feather_px < 0:
        return pred_bgr
    gt_b = gt_mask_u8 > 0
    if feather_px > 0:
        k = feather_px * 2 + 1
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        ext = ((cv2.dilate(gt_mask_u8, ker) > 0) & (~retained_mask_bool)) | gt_b
        alpha = cv2.GaussianBlur(ext.astype(np.float32), (0, 0), sigmaX=max(0.8, feather_px * 0.5))
        alpha[gt_b] = 1.0
        alpha[retained_mask_bool] = 0.0
        alpha[~ext] = 0.0
    else:
        alpha = gt_b.astype(np.float32)
    a3 = alpha[..., None]
    out = pred_bgr.astype(np.float32) * a3 + orig_bgr.astype(np.float32) * (1.0 - a3)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


class LamaInpainter:
    """In-process LaMa inference engine with fast cached multi-scale refinement."""

    def __init__(
        self,
        lama_repo_dir: Path,
        lama_model_path: Path,
        lama_checkpoint: str = "best.ckpt",
        refine: bool = False,
        refine_iters: int = 8,
        refine_lr: float = 0.002,
        refine_min_side: int = 256,
        refine_max_scales: int = 3,
        refine_px_budget: int = 1800000,
        device: str = "cuda",
    ) -> None:
        repo_str = str(lama_repo_dir.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        import torch
        from omegaconf import OmegaConf
        from saicinpainting.evaluation.data import pad_img_to_modulo, pad_tensor_to_modulo
        from saicinpainting.evaluation.refinement import (
            _erode_mask,
            _get_image_mask_pyramid,
            _l1_loss,
            _pyrdown,
            _pyrdown_mask,
        )
        from saicinpainting.evaluation.utils import move_to_device
        from saicinpainting.training.modules.ffc import FFCResnetBlock
        from saicinpainting.training.modules.pix2pixhd import ResnetBlock
        from saicinpainting.training.trainers import load_checkpoint

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        self._torch = torch
        self._pad_img_to_modulo = pad_img_to_modulo
        self._pad_tensor_to_modulo = pad_tensor_to_modulo
        self._move_to_device = move_to_device
        self._pyrdown = _pyrdown
        self._pyrdown_mask = _pyrdown_mask
        self._erode_mask = _erode_mask
        self._l1_loss = _l1_loss
        self._get_pyramid = _get_image_mask_pyramid
        self.refine = bool(refine)
        self.refine_iters = int(refine_iters)
        self.refine_lr = float(refine_lr)
        self.refine_min_side = int(refine_min_side)
        self.refine_max_scales = int(refine_max_scales)
        self.refine_px_budget = int(refine_px_budget)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        train_config_path = lama_model_path / "config.yaml"
        if not train_config_path.is_file():
            raise FileNotFoundError(f"LaMa config.yaml not found: {train_config_path}")
        ckpt_path = lama_model_path / "models" / lama_checkpoint
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"LaMa checkpoint not found: {ckpt_path}")

        with train_config_path.open("r", encoding="utf-8") as f:
            train_config = OmegaConf.create(yaml.safe_load(f))
        train_config.training_model.predict_only = True
        train_config.visualizer.kind = "noop"

        self.model = load_checkpoint(
            train_config, str(ckpt_path), strict=False, map_location="cpu"
        )
        self.model.freeze()
        self.model.to(self.device)

        # Pre-split generator once for zero-overhead multi-scale refinement
        self._forward_front = None
        self._forward_rear = None
        self._ekernel = None
        if self.refine:
            first_resblock_ind = 0
            for idl in range(len(self.model.generator.model)):
                if isinstance(self.model.generator.model[idl], (FFCResnetBlock, ResnetBlock)):
                    first_resblock_ind = idl
                    break
            self._forward_front = self.model.generator.model[:first_resblock_ind].to(self.device)
            self._forward_rear = self.model.generator.model[first_resblock_ind:].to(self.device)
            self._ekernel = (
                torch.from_numpy(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)).astype(bool))
                .float()
                .to(self.device)
            )

    def _refine_fast(self, img_t, mask_t, h: int, w: int):
        torch = self._torch
        batch = {
            "image": img_t,
            "mask": mask_t,
            "unpad_to_size": [torch.tensor([h]), torch.tensor([w])],
        }
        ls_images, ls_masks = self._get_pyramid(
            batch, self.refine_min_side, self.refine_max_scales, self.refine_px_budget
        )
        image_inpainted = None
        for image, mask in zip(ls_images, ls_masks):
            orig_shape = image.shape[2:]
            image = self._pad_tensor_to_modulo(image, 8).to(self.device, non_blocking=True)
            mask = self._pad_tensor_to_modulo(mask, 8).to(self.device, non_blocking=True)
            mask = (mask >= 1e-8).float()

            masked_image = torch.cat([image * (1.0 - mask), mask], dim=1)
            mask3 = mask.repeat(1, 3, 1, 1)
            with torch.no_grad():
                z1, z2 = self._forward_front(masked_image)

            if image_inpainted is None:
                with torch.no_grad():
                    pred = self._forward_rear((z1, z2))
                inpainted = mask3 * pred + (1.0 - mask3) * image
                image_inpainted = inpainted[:, :, : orig_shape[0], : orig_shape[1]].detach()
                continue

            ref_lower_res = image_inpainted.detach()
            z1 = z1.detach().requires_grad_(True)
            z2 = z2.detach().requires_grad_(True)
            opt = torch.optim.Adam([z1, z2], lr=self.refine_lr)
            mask_down = self._pyrdown_mask(
                mask[:, :1, : orig_shape[0], : orig_shape[1]], blur_mask=False, round_up=False
            )
            mask_down = self._erode_mask(mask_down, ekernel=self._ekernel).repeat(1, 3, 1, 1)

            pred = None
            for idi in range(self.refine_iters):
                opt.zero_grad(set_to_none=True)
                pred = self._forward_rear((z1, z2))
                pred_down = self._pyrdown(pred[:, :, : orig_shape[0], : orig_shape[1]])
                loss = self._l1_loss(pred, pred_down, ref_lower_res, mask3, mask_down, image, on_pred=True)
                if idi < self.refine_iters - 1:
                    loss.backward()
                    opt.step()

            inpainted = mask3 * pred.detach() + (1.0 - mask3) * image
            image_inpainted = inpainted[:, :, : orig_shape[0], : orig_shape[1]].detach()

        return image_inpainted

    def inpaint(self, img_bgr: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
        torch = self._torch
        h, w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_chw = np.transpose(img_rgb, (2, 0, 1))
        img_pad = self._pad_img_to_modulo(img_chw, 8)
        mask_pad = self._pad_img_to_modulo(mask_bool.astype(np.float32)[None, ...], 8)

        if self.refine:
            cur = self._refine_fast(
                torch.from_numpy(img_pad).unsqueeze(0),
                torch.from_numpy(mask_pad).unsqueeze(0),
                h,
                w,
            )
            cur_np = cur[0].permute(1, 2, 0).detach().cpu().numpy()
        else:
            with torch.no_grad():
                batch = self._move_to_device(
                    {
                        "image": torch.from_numpy(img_pad).unsqueeze(0),
                        "mask": (torch.from_numpy(mask_pad).unsqueeze(0) > 0).float(),
                    },
                    self.device,
                )
                out = self.model(batch)["inpainted"][0]
                cur_np = out.permute(1, 2, 0).detach().cpu().numpy()[:h, :w]

        res_rgb = np.clip(cur_np * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(res_rgb, cv2.COLOR_RGB2BGR)


def _quality_config_from_args(args: argparse.Namespace) -> QualityConfig:
    min_px = int(args.min_inst_area_px)
    if args.min_coco_ann_area and int(args.min_coco_ann_area) > 0:
        min_px = int(args.min_coco_ann_area)
    return QualityConfig(
        min_inst_area_px=min_px,
        min_inst_area_ratio=float(args.min_inst_area_ratio),
        max_inst_area_ratio=float(args.max_inst_area_ratio),
        max_border_touch=float(args.max_border_touch),
        min_solidity=float(args.min_solidity),
        max_connected_components=int(args.max_connected_components),
        enabled=(not bool(args.disable_quality_check)),
        min_in_delta=float(args.min_in_delta),
        min_changed_frac=float(args.min_changed_frac),
        max_seam_color_diff=float(args.max_seam_color_diff),
        max_leak_ratio=float(args.max_leak_ratio),
        min_blur_ratio=float(args.min_blur_ratio),
        max_seam_grad_ratio=float(args.max_seam_grad_ratio),
        max_retained_delta=float(args.max_retained_delta),
        min_quality_score=float(args.min_quality_score),
    )


def _load_stem_allowlist_file(path: Path) -> Set[int]:
    out: Set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tok = Path(line.split()[0]).stem
        if tok.isdigit():
            out.add(int(tok))
    return out


def _load_resume_records(path: Path) -> Dict[int, dict]:
    records: Dict[int, dict] = {}
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records[int(rec["img_id"])] = rec
            except Exception:
                continue
    return records


def _worker_run(args: argparse.Namespace) -> None:
    cv2.setNumThreads(1)
    qcfg = _quality_config_from_args(args)

    img_dir = args.data_dir / args.split
    ann_file = args.data_dir / "annotations" / f"instances_{args.split}.json"

    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ann_file))

    with args.plan_file.open("r", encoding="utf-8") as f:
        all_img_ids: List[int] = json.load(f)

    shard_img_ids = [
        img_id for i, img_id in enumerate(all_img_ids)
        if i % args.num_shards == args.shard_id
    ]

    cyws_root = args.cyws_root.expanduser().resolve()
    out_img_mask = cyws_root / "images_and_masks"
    out_inpainted = cyws_root / "inpainted"
    out_metadata = cyws_root / "metadata"
    _safe_mkdir(out_img_mask)
    _safe_mkdir(out_inpainted)
    _safe_mkdir(out_metadata)

    jpg_dir: Optional[Path] = None
    if args.output_dir is not None:
        jpg_dir = args.output_dir.expanduser().resolve()
        _safe_mkdir(jpg_dir)

    resume_log_path = cyws_root / f".progress_shard_{args.shard_id}.jsonl"
    done_records = _load_resume_records(resume_log_path) if args.resume else {}

    qual_jsonl_f = None
    if args.save_quality_jsonl:
        qpath = cyws_root / f".quality_shard_{args.shard_id}.jsonl"
        qual_jsonl_f = qpath.open("a" if args.resume else "w", encoding="utf-8")

    # Compute exact per-shard variant / image targets
    shard_target_variants = 0
    if args.target_variants > 0:
        base_q = args.target_variants // args.num_shards
        rem = args.target_variants % args.num_shards
        shard_target_variants = base_q + (1 if args.shard_id < rem else 0)

    shard_target_images = 0
    if args.target_images > 0:
        base_i = args.target_images // args.num_shards
        rem_i = args.target_images % args.num_shards
        shard_target_images = base_i + (1 if args.shard_id < rem_i else 0)

    inpainter = LamaInpainter(
        lama_repo_dir=args.lama_repo_dir,
        lama_model_path=args.lama_model_path,
        lama_checkpoint=args.lama_checkpoint,
        refine=args.refine,
        refine_iters=args.refine_iters,
        refine_lr=args.refine_lr,
        refine_min_side=args.refine_min_side,
        refine_max_scales=args.refine_max_scales,
        refine_px_budget=args.refine_px_budget,
        device="cuda",
    )

    stats = {
        "shard_id": args.shard_id,
        "attempted_images": 0,
        "valid_images": 0,
        "skipped_stage1_no_inst": 0,
        "skipped_stage2_all_rejected": 0,
        "resumed_images": 0,
        "lama_inferences": 0,
        "variants_passed": 0,
        "variants_rejected_stage2": 0,
        "unordered_pairs": 0,
        "score_sum": 0.0,
        "k_hist": {},
        "variant_hist": {},
        "geom_reject_counts": {},
        "stage2_reject_counts": {},
        "valid_img_ids": [],
    }

    t_start = time.time()
    progress_f = resume_log_path.open("a" if args.resume else "w", encoding="utf-8")

    try:
        for pos, img_id in enumerate(shard_img_ids, 1):
            if shard_target_variants > 0 and stats["variants_passed"] >= shard_target_variants:
                break
            if shard_target_images > 0 and stats["valid_images"] >= shard_target_images:
                break

            stats["attempted_images"] += 1

            # Resume fast-path
            if args.resume and img_id in done_records:
                rec = done_records[img_id]
                stats["resumed_images"] += 1
                n_var = int(rec.get("n_variants", 0))
                if n_var > 0:
                    bms = rec.get("bitmaps", [])
                    ok_files = (
                        (out_img_mask / f"{img_id}.png").is_file()
                        and (out_metadata / f"{img_id}.npy").is_file()
                        and all(
                            (out_img_mask / f"{img_id}_mask{bm}.png").is_file()
                            and (out_inpainted / f"{img_id}_mask{bm}.png").is_file()
                            for bm in bms
                        )
                    )
                    if ok_files:
                        stats["valid_images"] += 1
                        stats["variants_passed"] += n_var
                        n_views = n_var + 1
                        stats["unordered_pairs"] += n_views * (n_views - 1) // 2
                        stats["score_sum"] += float(rec.get("score_sum", 0.0))
                        k_key = str(rec.get("k", 1))
                        v_key = str(n_var)
                        stats["k_hist"][k_key] = stats["k_hist"].get(k_key, 0) + 1
                        stats["variant_hist"][v_key] = stats["variant_hist"].get(v_key, 0) + 1
                        stats["valid_img_ids"].append(int(img_id))
                        continue
                else:
                    status = rec.get("status", "")
                    if status == "stage1_skip":
                        stats["skipped_stage1_no_inst"] += 1
                    elif status == "stage2_skip":
                        stats["skipped_stage2_all_rejected"] += 1
                    continue

            info = coco.loadImgs(img_id)[0]
            img_path = img_dir / info["file_name"]
            if not img_path.is_file():
                continue

            h, w = int(info["height"]), int(info["width"])
            img_rng = random.Random(args.seed * 1000003 + int(img_id))

            # Stage 1: geometric instance filtering + disjoint multi-instance selection
            selected = select_instances_for_image(
                coco=coco,
                img_id=img_id,
                h=h,
                w=w,
                max_instances=args.max_instances,
                min_inst_gap_px=args.min_inst_gap_px,
                qcfg=qcfg,
                rng=img_rng,
                geom_reject_counts=stats["geom_reject_counts"],
            )
            kept, bitmaps = build_structured_bitmaps(
                selected,
                max_mask_area_ratio=args.max_mask_area_ratio,
                max_variants_per_image=args.cyws_variants_per_image,
            )
            if not kept or not bitmaps or len(kept) < int(args.min_instances):
                stats["skipped_stage1_no_inst"] += 1
                progress_f.write(json.dumps({"img_id": img_id, "status": "stage1_skip", "n_variants": 0}) + "\n")
                continue

            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None or img_bgr.shape[:2] != (h, w):
                continue

            # Run LaMa + Stage 2 quality gating in memory before writing anything to disk
            passed_results: Dict[int, Tuple[np.ndarray, np.ndarray, VariantQualityReport]] = {}
            for bm in bitmaps:
                gt_mask_u8, lama_mask_bool, erased_masks, retained_mask = make_gt_and_lama_masks(
                    kept, bm, h, w, args.mask_dilate_kernel
                )
                pred_bgr = inpainter.inpaint(img_bgr, lama_mask_bool)
                if int(args.feather_px) >= 0:
                    pred_bgr = composite_inpaint_protected(
                        img_bgr, pred_bgr, gt_mask_u8, retained_mask, feather_px=int(args.feather_px)
                    )
                stats["lama_inferences"] += 1

                rep = evaluate_inpaint_variant(
                    orig_bgr=img_bgr,
                    pred_bgr=pred_bgr,
                    gt_mask_u8=gt_mask_u8,
                    cfg=qcfg,
                    lama_mask_bool=lama_mask_bool,
                    erased_instance_masks=erased_masks,
                    retained_mask_bool=retained_mask,
                )
                if qual_jsonl_f is not None:
                    qrec = {"img_id": img_id, "raw_bitmap": bm, **rep.to_dict()}
                    qual_jsonl_f.write(json.dumps(qrec) + "\n")

                if rep.passed:
                    passed_results[bm] = (gt_mask_u8, pred_bgr, rep)
                else:
                    stats["variants_rejected_stage2"] += 1
                    for reason in rep.reject_reasons:
                        stats["stage2_reject_counts"][reason] = (
                            stats["stage2_reject_counts"].get(reason, 0) + 1
                        )

            if not passed_results:
                stats["skipped_stage2_all_rejected"] += 1
                progress_f.write(json.dumps({"img_id": img_id, "status": "stage2_skip", "n_variants": 0}) + "\n")
                continue

            # Compact surviving instances & bitmaps so metadata width == bitmap width
            final_kept, remapped = compact_instances_and_bitmaps(kept, sorted(passed_results.keys()))
            if not final_kept or not remapped or len(final_kept) < int(args.min_instances):
                stats["skipped_stage2_all_rejected"] += 1
                progress_f.write(json.dumps({"img_id": img_id, "status": "stage2_skip", "n_variants": 0}) + "\n")
                continue

            # If near exact shard target, optionally trim excess variants cleanly
            if shard_target_variants > 0:
                remaining_quota = shard_target_variants - stats["variants_passed"]
                if len(remapped) > remaining_quota:
                    # Keep highest-scoring subset of variants and re-compact
                    scored_old = sorted(
                        [old_bm for old_bm, _ in remapped],
                        key=lambda b: passed_results[b][2].score,
                        reverse=True,
                    )[:remaining_quota]
                    final_kept, remapped = compact_instances_and_bitmaps(kept, scored_old)

            # Write original PNG + metadata/{idx}.npy
            _atomic_imwrite_png(out_img_mask / f"{img_id}.png", img_bgr)
            meta_arr = np.empty(len(final_kept), dtype=object)
            for i, inst in enumerate(final_kept):
                meta_arr[i] = inst.ann
            _atomic_save_npy(out_metadata / f"{img_id}.npy", meta_arr)

            # Write surviving high-quality masks & inpainted images
            img_score_sum = 0.0
            final_bms: List[int] = []
            for old_bm, new_bm in remapped:
                gt_mask_u8, pred_bgr, rep = passed_results[old_bm]
                _atomic_imwrite_png(out_img_mask / f"{img_id}_mask{new_bm}.png", gt_mask_u8)
                _atomic_imwrite_png(out_inpainted / f"{img_id}_mask{new_bm}.png", pred_bgr)
                if jpg_dir is not None:
                    cv2.imwrite(str(jpg_dir / f"{img_id}_mask{new_bm}.jpg"), pred_bgr)
                img_score_sum += rep.score
                final_bms.append(new_bm)

            n_var = len(final_bms)
            stats["valid_images"] += 1
            stats["variants_passed"] += n_var
            n_views = n_var + 1
            stats["unordered_pairs"] += n_views * (n_views - 1) // 2
            stats["score_sum"] += img_score_sum
            k_key = str(len(final_kept))
            v_key = str(n_var)
            stats["k_hist"][k_key] = stats["k_hist"].get(k_key, 0) + 1
            stats["variant_hist"][v_key] = stats["variant_hist"].get(v_key, 0) + 1
            stats["valid_img_ids"].append(int(img_id))

            progress_f.write(
                json.dumps(
                    {
                        "img_id": img_id,
                        "status": "ok",
                        "k": len(final_kept),
                        "n_variants": n_var,
                        "bitmaps": final_bms,
                        "score_sum": round(img_score_sum, 3),
                    }
                )
                + "\n"
            )

            log_every = 50 if args.refine else 200
            if pos % log_every == 0 or pos == len(shard_img_ids) or (
                shard_target_variants > 0 and stats["variants_passed"] >= shard_target_variants
            ) or (
                shard_target_images > 0 and stats["valid_images"] >= shard_target_images
            ):
                progress_f.flush()
                elapsed = max(time.time() - t_start, 1e-3)
                inf_rate = stats["lama_inferences"] / elapsed
                pass_rate = (
                    100.0 * stats["variants_passed"] / max(stats["lama_inferences"], 1)
                    if stats["lama_inferences"] > 0
                    else 100.0
                )
                tgt_str = f"/{shard_target_variants}" if shard_target_variants > 0 else ""
                print(
                    f"[shard {args.shard_id:02d}/{args.num_shards}] "
                    f"scan={pos}/{len(shard_img_ids)} | imgs={stats['valid_images']} | "
                    f"vars={stats['variants_passed']}{tgt_str} (pass={pass_rate:.1f}%) | "
                    f"pairs={stats['unordered_pairs']} | {inf_rate:.1f} inf/s",
                    flush=True,
                )
    finally:
        progress_f.close()
        if qual_jsonl_f is not None:
            qual_jsonl_f.close()

    stats["elapsed_sec"] = round(time.time() - t_start, 2)
    stat_file = cyws_root / f".shard_stats_{args.shard_id}.json"
    with stat_file.open("w", encoding="utf-8") as f:
        json.dump(stats, f)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "COCO multi-instance LaMa inpainting + two-stage quality inspection; "
            "exports CYWS & MetaUAS-compatible coco-inpainted dataset."
        )
    )
    # Dataset & paths
    p.add_argument("--data-dir", type=Path, default=Path("./images"), help="COCO root containing <split>/ and annotations/")
    p.add_argument("--split", type=str, default="train2017")
    p.add_argument(
        "--cyws-root",
        type=Path,
        required=True,
        help="Output CYWS split root (writes images_and_masks/, inpainted/, metadata/, data_split.pkl, list_of_indices.npy)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional extra directory for .jpg copies of inpainted images (omit to save disk space & I/O)",
    )
    p.add_argument("--lama-repo-dir", type=Path, default=Path("/path/to/lama"))
    p.add_argument("--lama-model-path", type=Path, default=Path("/path/to/lama/big-lama"))
    p.add_argument("--lama-checkpoint", type=str, default="best.ckpt")
    p.add_argument("--refine", action="store_true", help="Enable LaMa multi-scale refiner for higher fidelity")
    p.add_argument("--refine-iters", type=int, default=8, help="Multi-scale refiner optimization iterations per scale")
    p.add_argument("--refine-lr", type=float, default=0.002, help="Multi-scale refiner learning rate")
    p.add_argument("--refine-min-side", type=int, default=256, help="Min side length for refinement pyramid (256 activates 2-scale refine on COCO)")
    p.add_argument("--refine-max-scales", type=int, default=3, help="Max scales in refinement pyramid")
    p.add_argument("--refine-px-budget", type=int, default=1800000, help="Max pixel budget H*W during refinement")

    # Parallelism & sampling control
    p.add_argument("--gpu-ids", type=str, default="0,0,1,1,2,2,3,3", help="Comma-separated GPU ID per worker")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--target-variants",
        type=int,
        default=0,
        help="Stop once N quality-passed inpainted variants are generated across all shards (0 = scan all images)",
    )
    p.add_argument(
        "--target-images",
        type=int,
        default=0,
        help="Stop once N quality-passed unique images are generated across all shards (0 = scan all images)",
    )
    p.add_argument(
        "--prioritize-multi-instance",
        action="store_true",
        help="Sort plan so COCO images with >=2 candidate instances are processed first before single-instance images",
    )
    p.add_argument(
        "--min-instances",
        type=int,
        default=1,
        help="Minimum surviving instances per image (set 2 to require multi-instance pairing only)",
    )
    p.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="If >0, randomly sample at most N COCO source images before sharding (0 = all images in split)",
    )
    p.add_argument("--cyws-train-rate", type=float, default=0.95)
    p.add_argument("--stem-allowlist-file", type=Path, default=None)

    # Multi-instance & mask construction rules
    p.add_argument("--max-instances", type=int, default=3, help="Max disjoint instances selected per image (2 or 3 recommended)")
    p.add_argument(
        "--cyws-variants-per-image",
        type=int,
        default=4,
        help="Max structured bitmap variants per image (K=2 -> up to 3; K=3 -> up to 4 or 7)",
    )
    p.add_argument("--max-mask-area-ratio", type=float, default=0.70, help="Max combined erased area ratio")
    p.add_argument("--min-inst-gap-px", type=int, default=5, help="Minimum pixel gap between selected disjoint instances")
    p.add_argument(
        "--mask-dilate-kernel",
        type=int,
        default=9,
        help="Elliptical dilation kernel (px) for LaMa input mask (0 disables; saved GT mask stays exact)",
    )
    p.add_argument(
        "--feather-px",
        type=int,
        default=3,
        help="Protected soft-alpha feather ring (px) outside GT mask to restore exact original background (-1 disables compositing)",
    )

    # Stage 1: pre-inpaint geometry quality thresholds
    p.add_argument("--min-inst-area-px", type=int, default=600)
    p.add_argument("--min-coco-ann-area", type=int, default=0, help="Legacy alias for --min-inst-area-px if >0")
    p.add_argument("--min-inst-area-ratio", type=float, default=0.008)
    p.add_argument("--max-inst-area-ratio", type=float, default=0.35)
    p.add_argument("--max-border-touch", type=float, default=0.20)
    p.add_argument("--min-solidity", type=float, default=0.48)
    p.add_argument("--max-connected-components", type=int, default=3)

    # Stage 2: post-inpaint LaMa quality inspection thresholds
    p.add_argument("--disable-quality-check", action="store_true", help="Disable Stage-2 LaMa quality filtering")
    p.add_argument("--min-quality-score", type=float, default=83.0)
    p.add_argument("--min-in-delta", type=float, default=24.0)
    p.add_argument("--min-changed-frac", type=float, default=0.70)
    p.add_argument("--max-seam-color-diff", type=float, default=20.0)
    p.add_argument("--max-leak-ratio", type=float, default=0.48)
    p.add_argument("--min-blur-ratio", type=float, default=0.32)
    p.add_argument("--max-seam-grad-ratio", type=float, default=1.50)
    p.add_argument("--max-retained-delta", type=float, default=10.0)
    p.add_argument("--save-quality-jsonl", action="store_true", help="Write per-variant quality metrics to quality_scores.jsonl")

    # Resume / reset
    p.add_argument("--resume", action="store_true", help="Resume from existing outputs and shard progress logs")
    p.add_argument("--reset", action="store_true", help="Delete existing generated dataset under --cyws-root before starting")

    # Internal worker arguments
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--shard-id", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--plan-file", type=Path, default=None, help=argparse.SUPPRESS)
    return p


def _build_worker_cmd(
    args: argparse.Namespace,
    shard_id: int,
    num_shards: int,
    plan_file: Path,
) -> List[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--data-dir", str(args.data_dir),
        "--split", args.split,
        "--cyws-root", str(args.cyws_root),
        "--lama-repo-dir", str(args.lama_repo_dir),
        "--lama-model-path", str(args.lama_model_path),
        "--lama-checkpoint", args.lama_checkpoint,
        "--seed", str(args.seed),
        "--target-variants", str(args.target_variants),
        "--target-images", str(args.target_images),
        "--min-instances", str(args.min_instances),
        "--max-instances", str(args.max_instances),
        "--cyws-variants-per-image", str(args.cyws_variants_per_image),
        "--max-mask-area-ratio", str(args.max_mask_area_ratio),
        "--min-inst-gap-px", str(args.min_inst_gap_px),
        "--mask-dilate-kernel", str(args.mask_dilate_kernel),
        "--feather-px", str(args.feather_px),
        "--refine-iters", str(args.refine_iters),
        "--refine-lr", str(args.refine_lr),
        "--refine-min-side", str(args.refine_min_side),
        "--refine-max-scales", str(args.refine_max_scales),
        "--refine-px-budget", str(args.refine_px_budget),
        "--min-inst-area-px", str(args.min_inst_area_px),
        "--min-coco-ann-area", str(args.min_coco_ann_area),
        "--min-inst-area-ratio", str(args.min_inst_area_ratio),
        "--max-inst-area-ratio", str(args.max_inst_area_ratio),
        "--max-border-touch", str(args.max_border_touch),
        "--min-solidity", str(args.min_solidity),
        "--max-connected-components", str(args.max_connected_components),
        "--min-quality-score", str(args.min_quality_score),
        "--min-in-delta", str(args.min_in_delta),
        "--min-changed-frac", str(args.min_changed_frac),
        "--max-seam-color-diff", str(args.max_seam_color_diff),
        "--max-leak-ratio", str(args.max_leak_ratio),
        "--min-blur-ratio", str(args.min_blur_ratio),
        "--max-seam-grad-ratio", str(args.max_seam_grad_ratio),
        "--max-retained-delta", str(args.max_retained_delta),
        "--worker",
        "--shard-id", str(shard_id),
        "--num-shards", str(num_shards),
        "--plan-file", str(plan_file),
    ]
    if args.output_dir is not None:
        cmd.extend(["--output-dir", str(args.output_dir)])
    if args.refine:
        cmd.append("--refine")
    if args.disable_quality_check:
        cmd.append("--disable-quality-check")
    if args.save_quality_jsonl:
        cmd.append("--save-quality-jsonl")
    if args.resume:
        cmd.append("--resume")
    return cmd


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.worker:
        _worker_run(args)
        return

    t_global = time.time()
    cyws_root = args.cyws_root.expanduser().resolve()
    args.cyws_root = cyws_root

    image_dir = args.data_dir / args.split
    ann_file = args.data_dir / "annotations" / f"instances_{args.split}.json"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"COCO image dir not found: {image_dir}")
    if not ann_file.is_file():
        raise FileNotFoundError(f"COCO annotation file not found: {ann_file}")

    if args.reset and cyws_root.exists():
        for sub in ("images_and_masks", "inpainted", "metadata"):
            p = cyws_root / sub
            if p.exists():
                shutil.rmtree(p)
        for fn in ("data_split.pkl", "list_of_indices.npy", "summary.json", "quality_scores.jsonl"):
            (cyws_root / fn).unlink(missing_ok=True)
        for pat in (".shard_stats_*.json", ".progress_shard_*.jsonl", ".quality_shard_*.jsonl", ".plan_img_ids.json"):
            for p in cyws_root.glob(pat):
                p.unlink(missing_ok=True)
        if args.output_dir is not None and args.output_dir.is_dir():
            shutil.rmtree(args.output_dir)

    _safe_mkdir(cyws_root)

    plan_file = cyws_root / ".plan_img_ids.json"
    if args.resume and plan_file.is_file():
        with plan_file.open("r", encoding="utf-8") as f:
            all_img_ids = json.load(f)
        print(f"[master] Resuming existing plan with {len(all_img_ids)} images from {plan_file}", flush=True)
    else:
        print(f"[master] Loading COCO index from {ann_file} ...", flush=True)
        with contextlib.redirect_stdout(io.StringIO()):
            coco = COCO(str(ann_file))
        all_img_ids = sorted(int(x) for x in coco.getImgIds())

        if args.stem_allowlist_file is not None:
            allow = _load_stem_allowlist_file(args.stem_allowlist_file)
            all_img_ids = [i for i in all_img_ids if i in allow]
            print(f"[master] Filtered by allowlist -> {len(all_img_ids)} images", flush=True)

        # Deterministic shuffle; optionally place multi-instance (>=2 candidate) images first
        rng = random.Random(args.seed)
        if args.prioritize_multi_instance:
            qcfg_plan = _quality_config_from_args(args)
            multi_ids: List[int] = []
            single_ids: List[int] = []
            for img_id in all_img_ids:
                info = coco.loadImgs(img_id)[0]
                img_area = float(int(info["height"]) * int(info["width"]))
                if img_area <= 0:
                    continue
                ann_ids = coco.getAnnIds(imgIds=img_id)
                anns = coco.loadAnns(ann_ids) if ann_ids else []
                valid_c = 0
                for a in anns:
                    if a.get("iscrowd", 0):
                        continue
                    if not is_valid_polygon_segmentation(a.get("segmentation")):
                        continue
                    area = float(a.get("area", 0.0))
                    ratio = area / img_area
                    if area >= qcfg_plan.min_inst_area_px * 0.5 and (
                        qcfg_plan.min_inst_area_ratio * 0.5 <= ratio <= qcfg_plan.max_inst_area_ratio * 1.25
                    ):
                        valid_c += 1
                        if valid_c >= 2:
                            break
                if valid_c >= 2:
                    multi_ids.append(img_id)
                elif valid_c == 1:
                    single_ids.append(img_id)
            rng.shuffle(multi_ids)
            rng.shuffle(single_ids)
            all_img_ids = multi_ids + single_ids
            print(
                f"[master] Multi-instance priority plan: {len(multi_ids)} multi-cand + {len(single_ids)} single-cand = {len(all_img_ids)} images",
                flush=True,
            )
        else:
            rng.shuffle(all_img_ids)
        if args.max_images > 0 and args.max_images < len(all_img_ids):
            all_img_ids = all_img_ids[: args.max_images]
            print(f"[master] Sampled {len(all_img_ids)} images (seed={args.seed})", flush=True)
        else:
            print(f"[master] Planned {len(all_img_ids)} shuffled COCO images", flush=True)

        with plan_file.open("w", encoding="utf-8") as f:
            json.dump(all_img_ids, f)

    gpu_ids = [g.strip() for g in args.gpu_ids.split(",") if g.strip() != ""]
    if not gpu_ids:
        raise ValueError("--gpu-ids must not be empty")
    num_shards = len(gpu_ids)

    procs = []
    for shard_id, gid in enumerate(gpu_ids):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gid
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        cmd = _build_worker_cmd(args, shard_id, num_shards, plan_file)
        print(f"[master] Spawn shard {shard_id:02d}/{num_shards} -> GPU {gid}", flush=True)
        procs.append(subprocess.Popen(cmd, env=env))

    codes = [p.wait() for p in procs]
    failed = [i for i, c in enumerate(codes) if c != 0]
    if failed:
        raise RuntimeError(f"Worker shards failed: {failed}, exit codes={codes}")

    # Aggregate shard statistics
    total_valid_ids: List[int] = []
    total_attempted = 0
    total_skip_s1 = 0
    total_skip_s2 = 0
    total_resumed = 0
    total_lama_inf = 0
    total_variants = 0
    total_rej_s2 = 0
    total_pairs = 0
    total_score_sum = 0.0
    k_hist: Dict[str, int] = {}
    variant_hist: Dict[str, int] = {}
    geom_rej: Dict[str, int] = {}
    s2_rej: Dict[str, int] = {}

    for shard_id in range(num_shards):
        sf = cyws_root / f".shard_stats_{shard_id}.json"
        with sf.open("r", encoding="utf-8") as f:
            st = json.load(f)
        total_valid_ids.extend(st["valid_img_ids"])
        total_attempted += st["attempted_images"]
        total_skip_s1 += st["skipped_stage1_no_inst"]
        total_skip_s2 += st["skipped_stage2_all_rejected"]
        total_resumed += st["resumed_images"]
        total_lama_inf += st["lama_inferences"]
        total_variants += st["variants_passed"]
        total_rej_s2 += st["variants_rejected_stage2"]
        total_pairs += st["unordered_pairs"]
        total_score_sum += float(st["score_sum"])
        for k, v in st["k_hist"].items():
            k_hist[k] = k_hist.get(k, 0) + v
        for k, v in st["variant_hist"].items():
            variant_hist[k] = variant_hist.get(k, 0) + v
        for k, v in st["geom_reject_counts"].items():
            geom_rej[k] = geom_rej.get(k, 0) + v
        for k, v in st["stage2_reject_counts"].items():
            s2_rej[k] = s2_rej.get(k, 0) + v
        sf.unlink(missing_ok=True)

    # Merge optional quality score logs
    if args.save_quality_jsonl:
        merged_q = cyws_root / "quality_scores.jsonl"
        with merged_q.open("w", encoding="utf-8") as out_f:
            for shard_id in range(num_shards):
                qf = cyws_root / f".quality_shard_{shard_id}.jsonl"
                if qf.is_file():
                    with qf.open("r", encoding="utf-8") as in_f:
                        shutil.copyfileobj(in_f, out_f)
                    qf.unlink(missing_ok=True)

    total_valid_ids = sorted(set(total_valid_ids))
    if not total_valid_ids:
        raise RuntimeError("Zero valid images passed quality checks.")

    # Write valid-only data_split.pkl & list_of_indices.npy
    rng_split = random.Random(args.seed)
    shuffled_ids = list(total_valid_ids)
    rng_split.shuffle(shuffled_ids)
    train_n = int(round(float(args.cyws_train_rate) * len(shuffled_ids)))
    train_n = max(1, min(train_n, len(shuffled_ids) - (1 if len(shuffled_ids) > 1 else 0)))
    train_ids = sorted(shuffled_ids[:train_n])
    val_ids = sorted(shuffled_ids[train_n:])

    with (cyws_root / "data_split.pkl").open("wb") as f:
        pickle.dump({"train": train_ids, "val": val_ids}, f)
    _atomic_save_npy(cyws_root / "list_of_indices.npy", np.array(total_valid_ids, dtype=np.int64))

    qcfg = _quality_config_from_args(args)
    mean_score = total_score_sum / max(total_variants, 1)
    summary = {
        "cyws_root": str(cyws_root),
        "coco_split": args.split,
        "seed": args.seed,
        "target_variants": args.target_variants,
        "generation_config": {
            "max_instances": args.max_instances,
            "cyws_variants_per_image": args.cyws_variants_per_image,
            "max_mask_area_ratio": args.max_mask_area_ratio,
            "min_inst_gap_px": args.min_inst_gap_px,
            "mask_dilate_kernel": args.mask_dilate_kernel,
            "refine": args.refine,
            "train_rate": args.cyws_train_rate,
        },
        "quality_config": qcfg.__dict__,
        "stats": {
            "attempted_images": total_attempted,
            "valid_images": len(total_valid_ids),
            "skipped_stage1_no_inst": total_skip_s1,
            "skipped_stage2_all_rejected": total_skip_s2,
            "resumed_images": total_resumed,
            "train_images": len(train_ids),
            "val_images": len(val_ids),
            "lama_inferences": total_lama_inf,
            "variants_passed": total_variants,
            "variants_rejected_stage2": total_rej_s2,
            "stage2_pass_rate": round(total_variants / max(total_variants + total_rej_s2, 1), 4),
            "mean_passed_quality_score": round(mean_score, 2),
            "total_unordered_change_pairs": total_pairs,
            "total_directed_change_pairs": total_pairs * 2,
            "instances_per_image_hist": dict(sorted(k_hist.items())),
            "variants_per_image_hist": dict(sorted(variant_hist.items())),
            "stage1_geom_reject_counts": dict(sorted(geom_rej.items(), key=lambda kv: -kv[1])),
            "stage2_quality_reject_counts": dict(sorted(s2_rej.items(), key=lambda kv: -kv[1])),
            "elapsed_sec": round(time.time() - t_global, 2),
        },
    }
    with (cyws_root / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Clean up resume helper files after clean completion
    for p in cyws_root.glob(".progress_shard_*.jsonl"):
        p.unlink(missing_ok=True)
    plan_file.unlink(missing_ok=True)

    print("[master] Done!", json.dumps(summary["stats"], indent=2), flush=True)


if __name__ == "__main__":
    main()
