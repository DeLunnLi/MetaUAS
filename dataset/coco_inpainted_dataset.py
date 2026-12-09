"""
Paper-aligned synthetic change-segmentation dataset for MetaUAS (arXiv:2505.09265, Sec. 3.3 & Appendix A).

Synthesizes three change types from MS-COCO + Big-LaMa + DTD without using any anomaly detection data:
  1. Object-level disappearance / appearance: CYWS Big-LaMa inpainted pairs (bidirectional view swapping)
  2. Object-level exchange: random COCO instance copy-paste
  3. Local-region change: DRAEM Perlin binary mask + DTD texture blending (p = 0.5)

Returns (prompt, query, mask) aligned in query pixel coordinates for MetaUAS.forward(query, prompt).
"""

from __future__ import annotations

import os
import pickle
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, PngImagePlugin
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import transforms
from torchvision.transforms.functional import pil_to_tensor

from .aug import UnifiedPipeline, rand_augmenter
from .perlin import rand_perlin_2d_np

import utils.general

PngImagePlugin.MAX_TEXT_CHUNK = 2 * (1024**2)

_PAIR_RE = re.compile(r"^(\d+)_mask(\d+)\.png$", re.IGNORECASE)
_STEM_RE = re.compile(r"^(\d+)_mask(\d+)$")


def _imread_safe(path_str: str, flags: int = cv2.IMREAD_COLOR):
    return cv2.imread(path_str, flags)


def _load_split_indices(root: Path, split: str) -> Set[int]:
    pkl = root / "data_split.pkl"
    if not pkl.is_file():
        raise FileNotFoundError(f"Missing data_split.pkl: {pkl}")
    with open(pkl, "rb") as f:
        d = pickle.load(f)
    if split not in d:
        raise KeyError(f"data_split.pkl has no key {split!r}, only {list(d.keys())}")
    return {int(x) for x in d[split]}


def group_inpainted_stems_by_idx(stems: List[str]) -> Dict[int, List[str]]:
    by: Dict[int, List[str]] = {}
    for s in stems:
        m = _STEM_RE.match(s)
        if m:
            by.setdefault(int(m.group(1)), []).append(s)
    for k in by:
        by[k].sort()
    return by


def build_inpainted_pair_stems(root: Path, index_set: Set[int]) -> List[str]:
    inp_dir = root / "inpainted"
    img_dir = root / "images_and_masks"
    if not inp_dir.is_dir() or not img_dir.is_dir():
        raise FileNotFoundError(f"Missing inpainted or images_and_masks under {root}")

    img_files = set(os.listdir(img_dir))
    stems: List[str] = []
    for name in os.listdir(inp_dir):
        if not name.lower().endswith(".png"):
            continue
        m = _PAIR_RE.match(name)
        if not m:
            continue
        idx = int(m.group(1))
        if idx not in index_set:
            continue
        stem = name[:-4]
        if f"{idx}.png" in img_files and f"{stem}.png" in img_files:
            stems.append(stem)

    stems.sort()
    if not stems:
        raise ValueError(f"No valid inpainted pairs found under {root}")
    return stems


def _scan_coco_images_for_exchange(
    coco_images_dir: Path,
    metadata_root: Optional[Path] = None,
) -> List[Tuple[str, str]]:
    if not coco_images_dir.is_dir():
        return []
    base = coco_images_dir.resolve()
    valid_exts = {".jpg", ".jpeg", ".png"}
    meta_stems: Optional[Set[str]] = None
    if metadata_root is not None and metadata_root.is_dir():
        meta_stems = {fn[:-4] for fn in os.listdir(metadata_root) if fn.endswith(".npy")}

    out: List[Tuple[str, str]] = []
    with os.scandir(base) as it:
        for entry in it:
            name = entry.name
            dot = name.rfind(".")
            if dot <= 0 or name[dot:].lower() not in valid_exts:
                continue
            stem = name[:dot]
            if meta_stems is not None:
                if stem not in meta_stems and not (stem.isdigit() and str(int(stem)) in meta_stems):
                    continue
            out.append((os.path.join(str(base), name), stem))
    out.sort(key=lambda x: x[1])
    return out


def paste_random_coco_instances(
    base_image_chw: torch.Tensor,
    coco_files: List[Tuple[str, str]],
    metadata_root: Path,
    exchange_max_area_ratio: float = 0.50,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Randomly paste one or multiple COCO polygon instances onto base_image_chw (Sec. 3.3 Exchange)."""
    h, w = int(base_image_chw.shape[-2]), int(base_image_chw.shape[-1])
    max_pixels = float(h * w) * float(exchange_max_area_ratio)
    if not coco_files:
        return base_image_chw, torch.zeros((h, w), dtype=torch.bool, device=base_image_chw.device)

    for _ in range(48):
        path, stem = random.choice(coco_files)
        ann_path = metadata_root / f"{stem}.npy"
        if not ann_path.is_file() and stem.isdigit():
            ann_path = metadata_root / f"{int(stem)}.npy"
        if not ann_path.is_file():
            continue
        annotations = np.load(ann_path, allow_pickle=True)
        if len(annotations) == 0:
            continue

        src_bgr = _imread_safe(path, cv2.IMREAD_COLOR)
        if src_bgr is None:
            continue
        src_h, src_w = src_bgr.shape[:2]

        order = list(range(len(annotations)))
        random.shuffle(order)
        combined_mask = np.zeros((h, w), dtype=bool)
        any_selected = False
        for i in order:
            inst_orig = utils.general.single_coco_annotation_to_mask_image(annotations[i], (src_h, src_w))
            if src_h != h or src_w != w:
                inst_resized = cv2.resize(inst_orig.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            else:
                inst_resized = inst_orig > 0
            trial_mask = combined_mask | inst_resized
            if float(trial_mask.sum()) <= max_pixels:
                combined_mask = trial_mask
                any_selected = True

        if not any_selected or int(combined_mask.sum()) == 0:
            continue

        src_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
        if src_h != h or src_w != w:
            interp = cv2.INTER_AREA if (src_h > h and src_w > w) else cv2.INTER_LINEAR
            src_rgb = cv2.resize(src_rgb, (w, h), interpolation=interp)

        src_t = torch.from_numpy(src_rgb).permute(2, 0, 1).float() / 255.0
        annotation_mask = torch.from_numpy(combined_mask).to(torch.bool)
        pasted = base_image_chw.clone()
        pasted[:, annotation_mask] = src_t[:, annotation_mask]
        return pasted, annotation_mask

    return base_image_chw, torch.zeros((h, w), dtype=torch.bool, device=base_image_chw.device)


class CocoInpaintedPairDataset(torch.utils.data.Dataset):
    """Standard MetaUAS synthetic change-pair dataset (Sec. 3.3)."""

    def __init__(
        self,
        pair_stems: List[str],
        root: Union[str, Path],
        target_size: Union[int, Tuple[int, int]] = 256,
        aug_kwargs: Optional[Dict[str, Any]] = None,
        *,
        local_region_p: float = 0.5,
        dtd_root: str = "/path/to/dtd/images",
        exchange_p: float = 0.5,
        coco_exchange_images_dir: str = "",
        coco_exchange_metadata_dir: str = "",
        exchange_max_area_ratio: float = 0.50,
        pre_affine_size: int = 448,
        sample_by_image: bool = True,
        return_uint8: bool = True,
    ):
        self._stems_by_idx: Dict[int, List[str]] = group_inpainted_stems_by_idx(list(pair_stems))
        self.sample_by_image = bool(sample_by_image)
        if self.sample_by_image:
            self.pair_stems = [self._stems_by_idx[k][0] for k in sorted(self._stems_by_idx.keys())]
        else:
            self.pair_stems = list(pair_stems)

        self.root = Path(root)
        self.local_region_p = float(local_region_p)
        self.exchange_p = float(exchange_p)
        self.exchange_max_area_ratio = float(exchange_max_area_ratio)
        self.return_uint8 = bool(return_uint8)
        self.dtd_root = str(dtd_root)

        self._dtd_paths: List[str] = []
        if self.local_region_p > 0.0:
            self._dtd_paths = sorted(str(p) for p in Path(self.dtd_root).glob("*/*.jpg"))
            if not self._dtd_paths:
                raise FileNotFoundError(f"No DTD textures found under {self.dtd_root} (expected */*.jpg)")

        self.aug = UnifiedPipeline(mode="registered", target_size=target_size, **(aug_kwargs or {}))
        if isinstance(target_size, (tuple, list)):
            self._ts = (int(target_size[0]), int(target_size[1]))
        else:
            self._ts = (int(target_size), int(target_size))
        self._work_ts = (int(pre_affine_size), int(pre_affine_size)) if int(pre_affine_size) > 0 else self._ts
        self._resize = transforms.Resize(self._ts, antialias=True)

        self._coco_files: List[Tuple[str, str]] = []
        self._metadata_root = Path(coco_exchange_metadata_dir).expanduser() if coco_exchange_metadata_dir else Path()
        img_dir = Path(coco_exchange_images_dir).expanduser() if coco_exchange_images_dir else Path()
        if self.exchange_p > 0.0:
            self._coco_files = _scan_coco_images_for_exchange(img_dir, self._metadata_root)
            if not self._coco_files or not self._metadata_root.is_dir():
                self.exchange_p = 0.0

    def __len__(self) -> int:
        return len(self.pair_stems)

    def _load_rgb(self, path: Path) -> torch.Tensor:
        th, tw = self._work_ts
        bgr = _imread_safe(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            im = Image.open(path).convert("RGB").resize((tw, th), Image.BILINEAR)
            return pil_to_tensor(im).float() / 255.0
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != th or rgb.shape[1] != tw:
            interp = cv2.INTER_AREA if (rgb.shape[0] > th and rgb.shape[1] > tw) else cv2.INTER_LINEAR
            rgb = cv2.resize(rgb, (tw, th), interpolation=interp)
        return torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float() / 255.0

    def _load_mask_long(self, path: Path) -> torch.Tensor:
        th, tw = self._work_ts
        m = _imread_safe(str(path), cv2.IMREAD_GRAYSCALE)
        if m is None:
            im = Image.open(path).convert("L").resize((tw, th), Image.NEAREST)
            return (pil_to_tensor(im).long() > 0).long()
        if m.shape[0] != th or m.shape[1] != tw:
            m = cv2.resize(m, (tw, th), interpolation=cv2.INTER_NEAREST)
        return torch.from_numpy((m > 0).astype(np.int64)).unsqueeze(0)

    def _cyws_random_two_views(self, idx: int, stem: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        stems_list = sorted(self._stems_by_idx.get(idx, []) or [stem])
        if stem not in stems_list:
            stems_list = sorted(set(stems_list) | {stem})

        view_ids = [-1] + list(range(len(stems_list)))
        a, b = random.sample(view_ids, 2)

        def rgb_view(vid: int) -> torch.Tensor:
            if vid == -1:
                return self._load_rgb(self.root / "images_and_masks" / f"{idx}.png")
            return self._load_rgb(self.root / "inpainted" / f"{stems_list[vid]}.png")

        def mask_view(vid: int) -> Optional[torch.Tensor]:
            if vid == -1:
                return None
            m = self._load_mask_long(self.root / "images_and_masks" / f"{stems_list[vid]}.png")
            return m[0] if m.dim() == 3 else m

        img_a = rgb_view(a)
        img_b = rgb_view(b)
        if a == -1 or b == -1:
            mk = mask_view(b if a == -1 else a)
            assert mk is not None
            mask_long = mk.to(torch.long)
        else:
            ma, mb = mask_view(a), mask_view(b)
            assert ma is not None and mb is not None
            mask_long = ((ma > 0) ^ (mb > 0)).to(torch.long)
        return img_a, img_b, mask_long

    def _synthesize_local_region_change(self, image_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Standard DRAEM Perlin + DTD texture local-region synthesis (Sec. 3.3)."""
        c, h0, w0 = int(image_tensor.shape[0]), int(image_tensor.shape[1]), int(image_tensor.shape[2])
        hp, wp = (512, 512) if (h0 >= 512 and w0 >= 512) else (256, 256)
        image = image_tensor.permute(1, 2, 0).cpu().numpy().astype(np.float32)

        anomaly_source_path = random.choice(self._dtd_paths)
        anomaly_source_img = _imread_safe(anomaly_source_path, cv2.IMREAD_COLOR)
        if anomaly_source_img is None:
            raise RuntimeError(f"Failed to read DTD texture: {anomaly_source_path}")
        anomaly_source_img = cv2.cvtColor(anomaly_source_img, cv2.COLOR_BGR2RGB)
        dtd_interp = cv2.INTER_AREA if (anomaly_source_img.shape[0] > h0 and anomaly_source_img.shape[1] > w0) else cv2.INTER_LINEAR
        anomaly_source_img = cv2.resize(anomaly_source_img, (w0, h0), interpolation=dtd_interp)
        anomaly_img_augmented = rand_augmenter()(image=anomaly_source_img).astype(np.float32) / 255.0

        perlin_scalex = 2 ** int(torch.randint(0, 6, (1,)).item())
        perlin_scaley = 2 ** int(torch.randint(0, 6, (1,)).item())
        perlin_noise = rand_perlin_2d_np((hp, wp), (perlin_scalex, perlin_scaley)).astype(np.float32)
        rot_mat = cv2.getRotationMatrix2D((wp * 0.5, hp * 0.5), random.uniform(-90.0, 90.0), 1.0)
        perlin_noise = cv2.warpAffine(perlin_noise, rot_mat, (wp, hp), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        if h0 != hp or w0 != wp:
            perlin_noise = cv2.resize(perlin_noise, (w0, h0), interpolation=cv2.INTER_CUBIC)

        perlin_thr = (perlin_noise > 0.5).astype(np.float32)
        min_fg = 16.0 * float(h0 * w0) / float(256 * 256)
        if float(perlin_thr.sum()) < min_fg:
            q_thr = float(np.percentile(perlin_noise, random.uniform(88.0, 97.0)))
            perlin_thr = (perlin_noise > q_thr).astype(np.float32)

        beta = float(torch.rand(1).item() * 0.8)
        mask3 = np.repeat(perlin_thr[..., None], repeats=c, axis=2)
        changed = (image * (1.0 - mask3) + (1.0 - beta) * mask3 * anomaly_img_augmented + beta * image * mask3).astype(np.float32)
        return torch.from_numpy(changed).permute(2, 0, 1).contiguous().float(), torch.from_numpy(perlin_thr).contiguous().float()

    def _downsample_rgb(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != self._ts:
            x = self._resize(x)
        if self.return_uint8:
            return x.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        return x.clamp(0.0, 1.0)

    def _downsample_mask(self, m: torch.Tensor) -> torch.Tensor:
        m = m.float()
        if m.dim() == 2:
            m = m.unsqueeze(0)
        if m.shape[-2:] != self._ts:
            had_fg = bool((m > 0.5).any())
            m_area = F.interpolate(m.unsqueeze(0), size=self._ts, mode="area").squeeze(0)
            m = (m_area >= 0.5).float()
            if had_fg and not bool((m > 0.5).any()):
                m = (m_area > 0.15).float()
        if self.return_uint8:
            return (m > 0.5).to(torch.uint8)
        return (m > 0.5).float()

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        stem = self.pair_stems[index]
        sm = _STEM_RE.match(stem)
        if not sm:
            raise ValueError(f"Invalid stem: {stem}")
        idx = int(sm.group(1))
        orig_path = self.root / "images_and_masks" / f"{idx}.png"

        do_local = (self.local_region_p > 0.0) and (random.random() < self.local_region_p)
        if do_local:
            image = self._load_rgb(orig_path)
            changed, lr_mask = self._synthesize_local_region_change(image)
            v0, v1, m0, m1, _ = self.aug.forward_local_region(image, changed, lr_mask)
        else:
            do_exchange = (
                self.exchange_p > 0.0
                and len(self._coco_files) > 0
                and self._metadata_root.is_dir()
                and (random.random() < self.exchange_p)
            )
            if do_exchange:
                image = self._load_rgb(orig_path)
                src_image, src_mask = paste_random_coco_instances(
                    image, self._coco_files, self._metadata_root, self.exchange_max_area_ratio
                )
                if int(src_mask.sum()) == 0:
                    do_exchange = False
            if do_exchange:
                v0, v1, m0, m1, _ = self.aug.forward_object_exchange(image, src_image, src_mask.float())
            else:
                img1, img2, mask_long = self._cyws_random_two_views(idx, stem)
                if mask_long.dim() == 3:
                    mask_long = mask_long[0]
                v0, v1, m0, m1, _ = self.aug.forward_object_level(img1, img2, mask_long)

        if random.random() < 0.5:
            p_out, q_out, m_out = v0, v1, m1
        else:
            p_out, q_out, m_out = v1, v0, m0

        return self._downsample_rgb(p_out), self._downsample_rgb(q_out), self._downsample_mask(m_out)


def _dataloader_worker_init(_worker_id: int) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def make_coco_inpainted_train_loader(
    root: str,
    target_size: Union[int, Tuple[int, int]],
    batch_size: int,
    world_size: int,
    local_rank: int,
    num_workers: int = 8,
    pin_memory: bool = True,
    aug_kwargs: Optional[Dict[str, Any]] = None,
    local_region_p: float = 0.5,
    dtd_root: str = "/path/to/dtd/images",
    exchange_p: float = 0.5,
    coco_exchange_images_dir: str = "",
    coco_exchange_metadata_dir: str = "",
    exchange_max_area_ratio: float = 0.50,
    pre_affine_size: int = 448,
    sample_by_image: bool = True,
    return_uint8: bool = True,
    prefetch_factor: int = 1,
) -> Tuple[Dict[str, Any], CocoInpaintedPairDataset, DistributedSampler, DataLoader]:
    root_p = Path(root).expanduser().resolve()
    train_idx = _load_split_indices(root_p, "train")
    stems = build_inpainted_pair_stems(root_p, train_idx)
    if isinstance(target_size, int):
        target_size = (target_size, target_size)

    ds = CocoInpaintedPairDataset(
        stems,
        root_p,
        target_size,
        aug_kwargs=aug_kwargs,
        local_region_p=float(local_region_p),
        dtd_root=str(dtd_root),
        exchange_p=float(exchange_p),
        coco_exchange_images_dir=str(coco_exchange_images_dir),
        coco_exchange_metadata_dir=str(coco_exchange_metadata_dir),
        exchange_max_area_ratio=float(exchange_max_area_ratio),
        pre_affine_size=int(pre_affine_size),
        sample_by_image=bool(sample_by_image),
        return_uint8=bool(return_uint8),
    )
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=local_rank, shuffle=True)
    loader = DataLoader(
        dataset=ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_dataloader_worker_init,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(prefetch_factor if num_workers > 0 else None),
    )
    return {"root": str(root_p), "num_scenes": len(ds), "num_stems": len(stems)}, ds, sampler, loader


def make_coco_inpainted_val_loader(
    root: str,
    target_size: Union[int, Tuple[int, int]],
    batch_size: int,
    world_size: int,
    local_rank: int,
    num_workers: int = 4,
    pin_memory: bool = True,
    aug_kwargs: Optional[Dict[str, Any]] = None,
    local_region_p: float = 0.5,
    dtd_root: str = "/path/to/dtd/images",
    exchange_p: float = 0.5,
    coco_exchange_images_dir: str = "",
    coco_exchange_metadata_dir: str = "",
    exchange_max_area_ratio: float = 0.50,
    pre_affine_size: int = 448,
    sample_by_image: bool = True,
    return_uint8: bool = True,
    prefetch_factor: int = 1,
) -> Tuple[CocoInpaintedPairDataset, DistributedSampler, DataLoader]:
    root_p = Path(root).expanduser().resolve()
    val_idx = _load_split_indices(root_p, "val")
    stems = build_inpainted_pair_stems(root_p, val_idx)
    if isinstance(target_size, int):
        target_size = (target_size, target_size)

    ds = CocoInpaintedPairDataset(
        stems,
        root_p,
        target_size,
        aug_kwargs=aug_kwargs,
        local_region_p=float(local_region_p),
        dtd_root=str(dtd_root),
        exchange_p=float(exchange_p),
        coco_exchange_images_dir=str(coco_exchange_images_dir),
        coco_exchange_metadata_dir=str(coco_exchange_metadata_dir),
        exchange_max_area_ratio=float(exchange_max_area_ratio),
        pre_affine_size=int(pre_affine_size),
        sample_by_image=bool(sample_by_image),
        return_uint8=bool(return_uint8),
    )
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=local_rank, shuffle=False)
    loader = DataLoader(
        dataset=ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_dataloader_worker_init,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(prefetch_factor if num_workers > 0 else None),
    )
    return ds, sampler, loader
