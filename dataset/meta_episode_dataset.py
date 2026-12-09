"""
Minimal Paper-Aligned One-Prompt Episodic Dataset for MetaUAS (Sec. 3.2 & 3.3).

For each base scene S_i, constructs a shared-prompt episode:
  - Support prompt `p_sup`      : normal reference view of S_i
  - Task 1 `(q_obj, m_obj)`     : Object-level change (LaMa appearance/disappearance or COCO exchange)
  - Task 2 `(q_loc, m_loc)`     : Local-region change (DRAEM Perlin + DTD texture)
  - Optional `q_norm` (mask = 0): Unchanged view of S_i under independent viewpoint & lighting
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader, DistributedSampler

from .aug import apply_transformation_to_mask
from .coco_inpainted_dataset import (
    CocoInpaintedPairDataset,
    _STEM_RE,
    _dataloader_worker_init,
    _load_split_indices,
    build_inpainted_pair_stems,
    paste_random_coco_instances,
)


class CocoMetaEpisodeDataset(CocoInpaintedPairDataset):
    """Yields shared-prompt episodes `(p_sup, q_obj, m_obj, q_loc, m_loc)` (+ `q_norm` when enabled)."""

    include_normal_query: bool = False

    def _warp_single_view(self, img_chw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = img_chw.unsqueeze(0)
        if not self.aug._use_color_after_geometry:
            x = self.aug.jit(x)

        aff_op = (
            self.aug.aff_large_rot
            if (self.aug.aff_large_rot is not None and random.random() < self.aug.large_rot_p)
            else self.aug.aff
        )
        if self.aug._aff_returns_transform:
            x, t = aff_op(x)
        else:
            x = aff_op(x)
            t = aff_op.transform_matrix
            if t is None:
                t = torch.eye(3, device=x.device, dtype=x.dtype).unsqueeze(0)

        if self.aug._use_color_after_geometry:
            x = self.aug.jit(x)
        return x.squeeze(0), t

    @staticmethod
    def _align_query_mask_to_prompt_fov(
        orig_mask_hw: torch.Tensor,
        t_prompt: torch.Tensor,
        t_query: torch.Tensor,
        hw: Tuple[int, int],
    ) -> torch.Tensor:
        m = orig_mask_hw.float()
        if m.dim() == 2:
            m = m.unsqueeze(0).unsqueeze(0)
        elif m.dim() == 3:
            m = m.unsqueeze(0)

        mp_t = apply_transformation_to_mask(m, t_prompt, hw)
        mq_t = apply_transformation_to_mask(m, t_query, hw)
        mp_inv = apply_transformation_to_mask(mp_t, torch.inverse(t_prompt), hw)
        mq_inv = apply_transformation_to_mask(mq_t, torch.inverse(t_query), hw)

        inter = (mp_inv > 0.5).float() * (mq_inv > 0.5).float()
        return apply_transformation_to_mask(inter, t_query, hw).squeeze(0)

    def __getitem__(self, index: int):
        stem = self.pair_stems[index]
        sm = _STEM_RE.match(stem)
        if not sm:
            raise ValueError(f"Invalid stem: {stem}")
        idx = int(sm.group(1))
        orig_path = self.root / "images_and_masks" / f"{idx}.png"

        support_base: Optional[torch.Tensor] = None
        q_obj_raw: Optional[torch.Tensor] = None
        m_obj_raw: Optional[torch.Tensor] = None

        do_exchange = (
            self.exchange_p > 0.0
            and len(self._coco_files) > 0
            and self._metadata_root.is_dir()
            and (random.random() < self.exchange_p)
        )
        if do_exchange:
            base_img = self._load_rgb(orig_path)
            pasted_img, pasted_mask = paste_random_coco_instances(
                base_img, self._coco_files, self._metadata_root, self.exchange_max_area_ratio
            )
            if int(pasted_mask.sum()) > 0:
                if random.random() < 0.5:
                    support_base, q_obj_raw = base_img, pasted_img
                else:
                    support_base, q_obj_raw = pasted_img, base_img
                m_obj_raw = pasted_mask.float()

        if support_base is None or q_obj_raw is None or m_obj_raw is None:
            img_a, img_b, mask_long = self._cyws_random_two_views(idx, stem)
            if mask_long.dim() == 3:
                mask_long = mask_long[0]
            support_base, q_obj_raw, m_obj_raw = img_a, img_b, mask_long.float()

        q_loc_raw, m_loc_raw = self._synthesize_local_region_change(support_base)

        if self.aug.hflip_p > 0.0 and random.random() < self.aug.hflip_p:
            support_base = torch.flip(support_base, dims=[-1])
            q_obj_raw = torch.flip(q_obj_raw, dims=[-1])
            m_obj_raw = torch.flip(m_obj_raw, dims=[-1])
            q_loc_raw = torch.flip(q_loc_raw, dims=[-1])
            m_loc_raw = torch.flip(m_loc_raw, dims=[-1])

        hw = (int(support_base.shape[-2]), int(support_base.shape[-1]))
        p_sup, t_sup = self._warp_single_view(support_base)
        q_obj, t_obj = self._warp_single_view(q_obj_raw)
        q_loc, t_loc = self._warp_single_view(q_loc_raw)

        m_obj = self._align_query_mask_to_prompt_fov(m_obj_raw, t_sup, t_obj, hw)
        m_loc = self._align_query_mask_to_prompt_fov(m_loc_raw, t_sup, t_loc, hw)

        if self.include_normal_query:
            q_norm, _ = self._warp_single_view(support_base)
            return (
                self._downsample_rgb(p_sup),
                self._downsample_rgb(q_obj),
                self._downsample_mask(m_obj),
                self._downsample_rgb(q_loc),
                self._downsample_mask(m_loc),
                self._downsample_rgb(q_norm),
            )
        return (
            self._downsample_rgb(p_sup),
            self._downsample_rgb(q_obj),
            self._downsample_mask(m_obj),
            self._downsample_rgb(q_loc),
            self._downsample_mask(m_loc),
        )


def make_coco_meta_episode_loader(
    root: str,
    target_size: Union[int, Tuple[int, int]],
    episodes_per_gpu: int,
    world_size: int,
    local_rank: int,
    num_workers: int = 12,
    pin_memory: bool = True,
    aug_kwargs: Optional[Dict[str, Any]] = None,
    dtd_root: str = "/path/to/dtd/images",
    exchange_p: float = 0.5,
    coco_exchange_images_dir: str = "",
    coco_exchange_metadata_dir: str = "",
    exchange_max_area_ratio: float = 0.50,
    pre_affine_size: int = 448,
    include_normal_query: bool = False,
    sample_by_image: bool = True,
    return_uint8: bool = True,
    prefetch_factor: int = 1,
) -> Tuple[Dict[str, Any], CocoMetaEpisodeDataset, DistributedSampler, DataLoader]:
    root_p = Path(root).expanduser().resolve()
    train_idx = _load_split_indices(root_p, "train")
    stems = build_inpainted_pair_stems(root_p, train_idx)
    if isinstance(target_size, int):
        target_size = (target_size, target_size)

    ds = CocoMetaEpisodeDataset(
        stems,
        root_p,
        target_size,
        aug_kwargs=aug_kwargs,
        local_region_p=1.0,
        dtd_root=str(dtd_root),
        exchange_p=float(exchange_p),
        coco_exchange_images_dir=str(coco_exchange_images_dir),
        coco_exchange_metadata_dir=str(coco_exchange_metadata_dir),
        exchange_max_area_ratio=float(exchange_max_area_ratio),
        pre_affine_size=int(pre_affine_size),
        sample_by_image=bool(sample_by_image),
        return_uint8=bool(return_uint8),
    )
    ds.include_normal_query = bool(include_normal_query)
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=local_rank, shuffle=True)
    loader = DataLoader(
        dataset=ds,
        batch_size=episodes_per_gpu,
        sampler=sampler,
        shuffle=False,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_dataloader_worker_init,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(prefetch_factor if num_workers > 0 else None),
    )
    return {"root": str(root_p), "num_episodes": len(ds)}, ds, sampler, loader
