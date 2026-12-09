#!/usr/bin/env python3
"""
Two-stage automated quality inspection for COCO-Inpainted (CYWS / MetaUAS) change pairs.

Stage 1 (Pre-inpaint geometry check, CPU-only):
  - Rejects crowd/RLE annotations, tiny noise masks, overly large objects,
    heavily border-truncated fragments, fragmented masks, and low-solidity cutouts.

Stage 2 (Post-inpaint LaMa quality check, milliseconds per variant):
  - Change visibility (Lab deltaE & changed pixel fraction, both overall and per-instance):
    rejects weak changes and cases where LaMa hallucinates a similar object back.
  - Background seam color continuity:
    rejects visible color blotches or ghosting halos along the erased boundary.
  - Outside leakage ratio & retained-instance protection:
    rejects variants where dilation leaks large changes outside the GT mask or
    corrupts retained instances.
  - Texture sharpness / blur ratio & boundary gradient halo ratio:
    rejects muddy/over-blurred fills and sharp cut-out seams.

Can also be executed standalone as a CLI auditing tool on any existing CYWS dataset root:
    python dataset/inpaint_quality.py --cyws-root /path/to/coco-inpainted/train
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class QualityConfig:
    """Thresholds for pre-inpaint geometry filtering and post-inpaint LaMa quality gating."""

    # Stage 1: pre-inpaint instance geometry
    min_inst_area_px: int = 600
    min_inst_area_ratio: float = 0.008
    max_inst_area_ratio: float = 0.35
    max_border_touch: float = 0.20
    min_solidity: float = 0.48
    max_connected_components: int = 3

    # Stage 2: post-inpaint LaMa quality gates (calibrated for ~52% top-tier pass rate -> 100K+ clean variants on COCO train2017)
    enabled: bool = True
    min_in_delta: float = 24.0
    min_changed_frac: float = 0.70
    delta_pixel_thresh: float = 12.0
    max_seam_color_diff: float = 20.0
    max_leak_ratio: float = 0.48
    min_blur_ratio: float = 0.32
    blur_bg_lap_min: float = 8.0
    max_seam_grad_ratio: float = 1.50
    max_retained_delta: float = 10.0
    min_quality_score: float = 83.0


@dataclass(frozen=True)
class InstanceGeomReport:
    passed: bool
    area_px: int
    area_ratio: float
    border_touch: float
    solidity: float
    big_cc: int
    reason: str = ""


@dataclass(frozen=True)
class VariantQualityReport:
    passed: bool
    score: float
    area_ratio: float
    in_delta: float
    changed_frac: float
    min_inst_delta: float
    min_inst_changed_frac: float
    seam_color_diff: float
    leak_ratio: float
    blur_ratio: float
    lap_bg: float
    seam_grad_ratio: float
    retained_delta: float
    reject_reasons: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "score": round(self.score, 2),
            "area_ratio": round(self.area_ratio, 4),
            "in_delta": round(self.in_delta, 2),
            "changed_frac": round(self.changed_frac, 4),
            "min_inst_delta": round(self.min_inst_delta, 2),
            "min_inst_changed_frac": round(self.min_inst_changed_frac, 4),
            "seam_color_diff": round(self.seam_color_diff, 2),
            "leak_ratio": round(self.leak_ratio, 4),
            "blur_ratio": round(self.blur_ratio, 3),
            "lap_bg": round(self.lap_bg, 2),
            "seam_grad_ratio": round(self.seam_grad_ratio, 3),
            "retained_delta": round(self.retained_delta, 2),
            "reject_reasons": list(self.reject_reasons),
        }


def is_valid_polygon_segmentation(seg: object) -> bool:
    """Return True if COCO segmentation is a non-empty list of valid polygons (>=3 points)."""
    if not isinstance(seg, list) or len(seg) == 0:
        return False
    for poly in seg:
        if isinstance(poly, list) and len(poly) >= 6:
            pts = set(zip(poly[0::2], poly[1::2]))
            if len(pts) >= 3:
                return True
    return False


def check_instance_geometry(
    mask_bool: np.ndarray,
    cfg: QualityConfig,
) -> InstanceGeomReport:
    """Stage-1 geometric quality check for a single candidate instance mask."""
    h, w = mask_bool.shape[:2]
    img_area = float(h * w)
    area_px = int(mask_bool.sum())
    if img_area <= 0 or area_px == 0:
        return InstanceGeomReport(False, 0, 0.0, 1.0, 0.0, 0, "empty_mask")

    area_ratio = area_px / img_area
    if area_px < cfg.min_inst_area_px:
        return InstanceGeomReport(False, area_px, area_ratio, 0.0, 0.0, 0, "too_small_px")
    if area_ratio < cfg.min_inst_area_ratio:
        return InstanceGeomReport(False, area_px, area_ratio, 0.0, 0.0, 0, "too_small_ratio")
    if area_ratio > cfg.max_inst_area_ratio:
        return InstanceGeomReport(False, area_px, area_ratio, 0.0, 0.0, 0, "too_large_ratio")

    mu8 = mask_bool.astype(np.uint8)
    n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(mu8, connectivity=8)
    min_cc_px = max(20, int(0.05 * area_px))
    big_cc = sum(1 for i in range(1, n_cc) if int(stats_cc[i, cv2.CC_STAT_AREA]) >= min_cc_px)
    if big_cc == 0 or big_cc > cfg.max_connected_components:
        return InstanceGeomReport(False, area_px, area_ratio, 0.0, 0.0, big_cc, "fragmented_cc")

    contours, _ = cv2.findContours(mu8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return InstanceGeomReport(False, area_px, area_ratio, 1.0, 0.0, big_cc, "no_contour")

    perim = float(sum(cv2.arcLength(c, True) for c in contours))
    border_px = int(
        mask_bool[0, :].sum()
        + mask_bool[-1, :].sum()
        + mask_bool[:, 0].sum()
        + mask_bool[:, -1].sum()
    )
    border_touch = border_px / max(perim, 1.0)
    if border_touch > cfg.max_border_touch:
        return InstanceGeomReport(
            False, area_px, area_ratio, border_touch, 0.0, big_cc, "border_truncated"
        )

    largest_c = max(contours, key=cv2.contourArea)
    c_area = float(cv2.contourArea(largest_c))
    hull_area = max(float(cv2.contourArea(cv2.convexHull(largest_c))), 1.0)
    solidity = c_area / hull_area
    if solidity < cfg.min_solidity:
        return InstanceGeomReport(
            False, area_px, area_ratio, border_touch, solidity, big_cc, "low_solidity"
        )

    return InstanceGeomReport(True, area_px, area_ratio, border_touch, solidity, big_cc, "")


def evaluate_inpaint_variant(
    orig_bgr: np.ndarray,
    pred_bgr: np.ndarray,
    gt_mask_u8: np.ndarray,
    cfg: QualityConfig,
    *,
    lama_mask_bool: Optional[np.ndarray] = None,
    erased_instance_masks: Optional[Sequence[np.ndarray]] = None,
    retained_mask_bool: Optional[np.ndarray] = None,
) -> VariantQualityReport:
    """
    Stage-2 quality evaluation for a LaMa-inpainted variant.

    Args:
        orig_bgr: Original BGR uint8 image (H, W, 3).
        pred_bgr: LaMa inpainted BGR uint8 image (H, W, 3).
        gt_mask_u8: Exact ground-truth erasure mask (H, W) uint8 {0, 255}.
        cfg: QualityConfig thresholds.
        lama_mask_bool: Optional dilated mask actually fed to LaMa. If omitted,
            approximated via 17px elliptical dilation of gt_mask_u8.
        erased_instance_masks: Optional list of individual bool masks erased in
            this variant, used to verify every single erased instance actually changed.
        retained_mask_bool: Optional union bool mask of retained selected instances,
            verified to remain undamaged.
    """
    h, w = gt_mask_u8.shape[:2]
    m = gt_mask_u8 > 127
    area = int(m.sum())
    area_ratio = area / float(max(h * w, 1))
    if area == 0:
        return VariantQualityReport(
            passed=False,
            score=0.0,
            area_ratio=0.0,
            in_delta=0.0,
            changed_frac=0.0,
            min_inst_delta=0.0,
            min_inst_changed_frac=0.0,
            seam_color_diff=99.0,
            leak_ratio=9.9,
            blur_ratio=0.0,
            lap_bg=0.0,
            seam_grad_ratio=9.9,
            retained_delta=0.0,
            reject_reasons=("empty_gt_mask",),
        )

    orig_lab = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    pred_lab = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff_lab = np.linalg.norm(orig_lab - pred_lab, axis=2)

    in_delta = float(diff_lab[m].mean())
    changed_frac = float((diff_lab[m] > cfg.delta_pixel_thresh).mean())

    # Per-instance erasure verification (for multi-instance masks)
    min_inst_delta = in_delta
    min_inst_changed_frac = changed_frac
    if erased_instance_masks:
        for imask in erased_instance_masks:
            if imask.any():
                d_i = float(diff_lab[imask].mean())
                c_i = float((diff_lab[imask] > cfg.delta_pixel_thresh).mean())
                if d_i < min_inst_delta:
                    min_inst_delta = d_i
                if c_i < min_inst_changed_frac:
                    min_inst_changed_frac = c_i

    # Retained instance safety verification
    retained_delta = 0.0
    if retained_mask_bool is not None and retained_mask_bool.any():
        retained_delta = float(diff_lab[retained_mask_bool].mean())

    # Morphological rings for seam continuity, leakage, blur, and gradient checks
    mu8 = m.astype(np.uint8)
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    inner_edge = m & (~(cv2.erode(mu8, k11) > 0))
    if not inner_edge.any():
        inner_edge = m

    if lama_mask_bool is not None:
        lm_u8 = lama_mask_bool.astype(np.uint8)
        dilate_ring = lama_mask_bool & (~m)
        bg_ring = (cv2.dilate(lm_u8, k25) > 0) & (~lama_mask_bool)
    else:
        dil17 = cv2.dilate(mu8, k17) > 0
        dilate_ring = dil17 & (~m)
        bg_ring = (cv2.dilate(dil17.astype(np.uint8), k25) > 0) & (~dil17)

    if bg_ring.any():
        in_col = pred_lab[inner_edge].mean(axis=0)
        bg_col = pred_lab[bg_ring].mean(axis=0)
        seam_color_diff = float(np.linalg.norm(in_col - bg_col))
    else:
        seam_color_diff = 50.0

    leak_delta = float(diff_lab[dilate_ring].mean()) if dilate_ring.any() else 0.0
    leak_ratio = leak_delta / max(in_delta, 1.0)

    pred_gray = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(pred_gray, cv2.CV_32F, ksize=3))
    lap_in = float(lap[m].mean())
    lap_bg = float(lap[bg_ring].mean()) if bg_ring.any() else lap_in
    blur_ratio = (lap_in + 2.0) / (lap_bg + 2.0)

    gx = cv2.Sobel(pred_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(pred_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    seam_band = (cv2.dilate(mu8, k5) > 0) & (~(cv2.erode(mu8, k5) > 0))
    seam_grad = float(grad[seam_band].mean()) if seam_band.any() else 0.0
    bg_grad = float(grad[bg_ring].mean()) if bg_ring.any() else 1.0
    seam_grad_ratio = (seam_grad + 5.0) / (bg_grad + 5.0)

    # Composite quality score in [0, 100]
    s_change = min(1.0, in_delta / 35.0) * 0.5 + min(1.0, changed_frac / 0.85) * 0.5
    s_inst = (
        min(1.0, min_inst_delta / 30.0) * 0.5 + min(1.0, min_inst_changed_frac / 0.80) * 0.5
    )
    s_seam = max(0.0, 1.0 - max(0.0, seam_color_diff - 10.0) / 35.0)
    s_leak = max(0.0, 1.0 - max(0.0, leak_ratio - 0.15) / 0.45)
    s_grad = max(0.0, 1.0 - max(0.0, seam_grad_ratio - 1.15) / 1.5)
    s_blur = min(1.0, blur_ratio / 0.45) if lap_bg > cfg.blur_bg_lap_min else 1.0
    s_ret = max(0.0, 1.0 - max(0.0, retained_delta - 3.0) / 15.0)
    score = 100.0 * (
        0.24 * s_change
        + 0.14 * s_inst
        + 0.22 * s_seam
        + 0.15 * s_leak
        + 0.11 * s_grad
        + 0.09 * s_blur
        + 0.05 * s_ret
    )

    reasons: List[str] = []
    if cfg.enabled:
        if in_delta < cfg.min_in_delta:
            reasons.append("weak_change_delta")
        if changed_frac < cfg.min_changed_frac:
            reasons.append("low_changed_frac")
        if min_inst_delta < cfg.min_in_delta * 0.80:
            reasons.append("weak_sub_instance_delta")
        if min_inst_changed_frac < cfg.min_changed_frac * 0.85:
            reasons.append("low_sub_instance_frac")
        if seam_color_diff > cfg.max_seam_color_diff:
            reasons.append("seam_color_artifact")
        if leak_ratio > cfg.max_leak_ratio:
            reasons.append("outside_leakage")
        if lap_bg > cfg.blur_bg_lap_min and blur_ratio < cfg.min_blur_ratio:
            reasons.append("over_blurred_fill")
        if seam_grad_ratio > cfg.max_seam_grad_ratio:
            reasons.append("boundary_grad_halo")
        if retained_delta > cfg.max_retained_delta:
            reasons.append("retained_corrupted")
        if score < cfg.min_quality_score:
            reasons.append("low_composite_score")

    return VariantQualityReport(
        passed=(len(reasons) == 0),
        score=score,
        area_ratio=area_ratio,
        in_delta=in_delta,
        changed_frac=changed_frac,
        min_inst_delta=min_inst_delta,
        min_inst_changed_frac=min_inst_changed_frac,
        seam_color_diff=seam_color_diff,
        leak_ratio=leak_ratio,
        blur_ratio=blur_ratio,
        lap_bg=lap_bg,
        seam_grad_ratio=seam_grad_ratio,
        retained_delta=retained_delta,
        reject_reasons=tuple(reasons),
    )


def _cli_audit() -> None:
    p = argparse.ArgumentParser(description="Audit quality of an existing CYWS coco-inpainted dataset.")
    p.add_argument("--cyws-root", type=Path, required=True)
    p.add_argument("--max-variants", type=int, default=2000)
    p.add_argument("--min-quality-score", type=float, default=83.0)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    cfg = QualityConfig(min_quality_score=args.min_quality_score)
    img_dir = args.cyws_root / "images_and_masks"
    inp_dir = args.cyws_root / "inpainted"

    files = sorted(inp_dir.glob("*.png"))
    if args.max_variants > 0:
        files = files[: args.max_variants]

    orig_cache: Dict[int, np.ndarray] = {}
    scores: List[float] = []
    passed = 0
    reason_counts: Dict[str, int] = {}

    for pf in files:
        stem = pf.stem
        if "_mask" not in stem:
            continue
        idx = int(stem.split("_mask", 1)[0])
        if idx not in orig_cache:
            if len(orig_cache) > 64:
                orig_cache.clear()
            im = cv2.imread(str(img_dir / f"{idx}.png"))
            if im is None:
                continue
            orig_cache[idx] = im
        pred = cv2.imread(str(pf))
        mask_u8 = cv2.imread(str(img_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if pred is None or mask_u8 is None:
            continue
        rep = evaluate_inpaint_variant(orig_cache[idx], pred, mask_u8, cfg)
        scores.append(rep.score)
        if rep.passed:
            passed += 1
        else:
            for r in rep.reject_reasons:
                reason_counts[r] = reason_counts.get(r, 0) + 1

    arr = np.array(scores, dtype=np.float32) if scores else np.array([0.0])
    summary = {
        "cyws_root": str(args.cyws_root),
        "evaluated_variants": len(scores),
        "passed_variants": passed,
        "pass_rate": round(passed / max(len(scores), 1), 4),
        "score_percentiles": {
            str(q): round(float(np.percentile(arr, q)), 2) for q in (5, 10, 25, 50, 75, 90, 95)
        },
        "reject_reason_counts": dict(sorted(reason_counts.items(), key=lambda kv: -kv[1])),
    }
    print(json.dumps(summary, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    _cli_audit()
