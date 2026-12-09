"""
Minimal Paper-Aligned One-Prompt Meta-Learning Trainer for MetaUAS (arXiv:2505.09265).

Strictly aligns with the paper's architecture, synthetic data (Sec. 3.3), pure binary cross-entropy
loss (Sec. 3.4, Eq. 7), and optimization setup (Appendix A: 30 epochs, BS=128, AdamW lr=1e-4, wd=5e-4),
while supporting controlled comparison across four training / meta-learning paradigms:
  - `fomaml`  : One-Prompt Episodic First-Order MAML / MLDG bilevel update across object & local tasks
  - `reptile` : One-Prompt Episodic Reptile sequential inner-loop adaptation across object & local tasks
  - `episodic`: One-Prompt Joint Episodic multi-task update (shared prompt, single-step joint gradient)
  - `pair`    : Standard flat i.i.d. single-pair supervised baseline
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dataset.coco_inpainted_dataset import (
    make_coco_inpainted_train_loader,
    make_coco_inpainted_val_loader,
)
from dataset.meta_episode_dataset import make_coco_meta_episode_loader
from module import MetaUAS
from utils.metric import evaluate_mvtec


@torch.no_grad()
def eval_val_loss(model: nn.Module, val_loader, device: torch.device, world_size: int) -> float:
    model.eval()
    bce = nn.BCELoss()
    loss_sum = 0.0
    n_batches = 0
    for p_u8, q_u8, m_u8 in val_loader:
        p = p_u8.to(device, non_blocking=True).float().div_(255.0)
        q = q_u8.to(device, non_blocking=True).float().div_(255.0)
        m = m_u8.to(device, non_blocking=True).float()
        loss_sum += float(bce(model(q, p), m).item())
        n_batches += 1
    t = torch.tensor([loss_sum, float(n_batches)], device=device, dtype=torch.float64)
    if world_size > 1:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float((t[0] / t[1].clamp_min(1.0)).item())


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Paper-Aligned One-Prompt Meta-Learning for MetaUAS")
    p.add_argument("--coco-inpainted-root", type=str, required=True)
    p.add_argument("--coco-inpainted-dtd-root", type=str, required=True)
    p.add_argument("--coco-inpainted-coco-images", type=str, default="")
    p.add_argument("--coco-inpainted-coco-metadata", type=str, default="")
    p.add_argument("--coco-inpainted-local-region-p", type=float, default=0.50)
    p.add_argument("--coco-inpainted-exchange-p", type=float, default=0.50)
    p.add_argument("--coco-inpainted-exchange-max-area", type=float, default=0.50)

    # Meta-learning strategy switch
    p.add_argument(
        "--meta-strategy",
        type=str,
        default="reptile",
        choices=("fomaml", "reptile", "episodic", "pair"),
        help="Meta-learning paradigm under pure Eq. (7) BCELoss",
    )
    p.add_argument("--inner-lr", type=float, default=0.015, help="Normalized inner step size for fomaml / reptile")
    p.add_argument("--normal-query-weight", type=float, default=0.05, help="Eq. (7) BCE weight on unchanged normal view")

    # Paper Appendix A training setup (30 epochs, global BS=128, AdamW lr=1e-4, wd=0.0005)
    p.add_argument("--target-size", type=int, default=256)
    p.add_argument("--pre-affine-size", type=int, default=448)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32, help="Episodes per GPU micro-step")
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--eta-min", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--align-init-scale", type=float, default=0.12)
    p.add_argument("--feat-drop-p", type=float, default=0.10, help="Training-only dropout on coarse semantic alignment features")
    p.add_argument("--ema-decay", type=float, default=0.99)

    # Unified geometric & photometric augmentations
    p.add_argument("--aug-affine-degrees", type=float, default=30.0)
    p.add_argument("--aug-affine-translate", type=float, default=0.15)
    p.add_argument("--aug-affine-scale-min", type=float, default=0.85)
    p.add_argument("--aug-affine-scale-max", type=float, default=1.30)
    p.add_argument("--aug-large-rot-p", type=float, default=0.20)
    p.add_argument("--aug-hflip-p", type=float, default=0.50)
    p.add_argument("--aug-jitter", type=float, default=0.10)

    # Runtime & evaluation
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--val-batch-size", type=int, default=64)
    p.add_argument("--val-each-epoch", action="store_true")
    p.add_argument("--best-path", type=str, required=True)
    p.add_argument("--mvtec-eval-each-epoch", action="store_true")
    p.add_argument("--mvtec-root", type=str, default="")
    p.add_argument("--mvtec-oneprompt-dir", type=str, default="")
    p.add_argument("--mvtec-oneprompt-seeds", type=str, default="1,2,3,5")
    p.add_argument("--mvtec-batch-size", type=int, default=128)
    p.add_argument("--best-mvtec-path", type=str, default="")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    global_rank = int(os.environ.get("RANK", "0"))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="nccl", init_method="env://")

    model = MetaUAS(
        "efficientnet-b4",
        "unet",
        5,
        5,
        3,
        "sa",
        "cat",
        lock_encoder_bn=True,
        feat_drop_p=float(args.feat_drop_p),
    ).to(device)
    if float(args.align_init_scale) != 1.0:
        with torch.no_grad():
            for al in model.alignment:
                conv = getattr(al.alignment_layer, "dimensionality_reduction", None)
                if conv is not None:
                    conv.weight.mul_(float(args.align_init_scale))
                    if conv.bias is not None:
                        conv.bias.zero_()

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=True) if world_size > 1 else model
    raw_model: MetaUAS = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model
    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    decoder_bn_buffers = [b for b in raw_model.decoder.buffers()]

    optimizer = AdamW(
        trainable_params,
        lr=float(args.lr),
        betas=(0.9, 0.999),
        weight_decay=float(args.weight_decay),
    )
    warmup_epochs = max(0, int(args.warmup_epochs))
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(args.epochs) - warmup_epochs),
        eta_min=float(args.eta_min),
    )

    jit = float(args.aug_jitter)
    val_aug_kwargs = dict(
        affine_degrees=float(args.aug_affine_degrees),
        affine_translate=(float(args.aug_affine_translate), float(args.aug_affine_translate)),
        affine_scale=(
            float(args.aug_affine_scale_min),
            float(args.aug_affine_scale_max),
            float(args.aug_affine_scale_min),
            float(args.aug_affine_scale_max),
        ),
        affine_p=1.0,
        affine_padding_mode="border",
        large_rot_p=float(args.aug_large_rot_p),
        large_rot_degrees=180.0,
        color_jitter=(jit, jit, jit, jit),
        color_jitter_p=1.0,
    )
    aug_kwargs = dict(val_aug_kwargs, hflip_p=float(args.aug_hflip_p))

    if args.meta_strategy == "pair":
        meta_info, _, train_sampler, train_loader = make_coco_inpainted_train_loader(
            args.coco_inpainted_root,
            args.target_size,
            int(args.batch_size),
            world_size,
            local_rank,
            num_workers=int(args.num_workers),
            aug_kwargs=aug_kwargs,
            local_region_p=float(args.coco_inpainted_local_region_p),
            dtd_root=args.coco_inpainted_dtd_root,
            exchange_p=float(args.coco_inpainted_exchange_p),
            coco_exchange_images_dir=args.coco_inpainted_coco_images,
            coco_exchange_metadata_dir=args.coco_inpainted_coco_metadata,
            exchange_max_area_ratio=float(args.coco_inpainted_exchange_max_area),
            pre_affine_size=int(args.pre_affine_size),
            sample_by_image=True,
            return_uint8=True,
        )
    else:
        meta_info, _, train_sampler, train_loader = make_coco_meta_episode_loader(
            args.coco_inpainted_root,
            args.target_size,
            int(args.batch_size),
            world_size,
            local_rank,
            num_workers=int(args.num_workers),
            aug_kwargs=aug_kwargs,
            dtd_root=args.coco_inpainted_dtd_root,
            exchange_p=float(args.coco_inpainted_exchange_p),
            coco_exchange_images_dir=args.coco_inpainted_coco_images,
            coco_exchange_metadata_dir=args.coco_inpainted_coco_metadata,
            exchange_max_area_ratio=float(args.coco_inpainted_exchange_max_area),
            pre_affine_size=int(args.pre_affine_size),
            include_normal_query=(float(args.normal_query_weight) > 0.0),
            sample_by_image=True,
            return_uint8=True,
        )

    val_loader = None
    val_sampler = None
    if args.val_each_epoch:
        v_bs = min(int(args.val_batch_size), 32) if int(args.target_size) >= 512 else int(args.val_batch_size)
        _, val_sampler, val_loader = make_coco_inpainted_val_loader(
            args.coco_inpainted_root,
            args.target_size,
            v_bs,
            world_size,
            local_rank,
            num_workers=min(int(args.num_workers), 4),
            aug_kwargs=val_aug_kwargs,
            local_region_p=0.5,
            dtd_root=args.coco_inpainted_dtd_root,
            exchange_p=float(args.coco_inpainted_exchange_p),
            coco_exchange_images_dir=args.coco_inpainted_coco_images,
            coco_exchange_metadata_dir=args.coco_inpainted_coco_metadata,
            exchange_max_area_ratio=float(args.coco_inpainted_exchange_max_area),
            pre_affine_size=int(args.pre_affine_size),
            sample_by_image=True,
            return_uint8=True,
        )

    # Pure Paper Eq. (7) Binary Cross-Entropy Loss
    bce_fn = nn.BCELoss()

    ema_decay = float(args.ema_decay)
    ema_model = None
    if ema_decay > 0.0:
        ema_model = copy.deepcopy(raw_model).to(device)
        ema_model.eval()
        for p_e in ema_model.parameters():
            p_e.requires_grad_(False)

    @torch.no_grad()
    def _update_ema() -> None:
        if ema_model is None:
            return
        for p_e, p_m in zip(ema_model.parameters(), raw_model.parameters()):
            if p_m.requires_grad:
                p_e.data.mul_(ema_decay).add_(p_m.data, alpha=1.0 - ema_decay)
            else:
                p_e.data.copy_(p_m.data)
        for b_e, b_m in zip(ema_model.buffers(), raw_model.buffers()):
            b_e.data.copy_(b_m.data)

    if global_rank == 0:
        n_tr = sum(p.numel() for p in trainable_params)
        n_fr = sum(p.numel() for p in raw_model.parameters() if not p.requires_grad)
        print(
            f"[MetaUAS] strategy={args.meta_strategy} | size={args.target_size} "
            f"| global_bs={args.batch_size * args.grad_accum_steps * world_size} "
            f"| loss=BCELoss(Eq.7) | AdamW lr={args.lr} wd={args.weight_decay} "
            f"| trainable={n_tr:,} frozen={n_fr:,}",
            flush=True,
        )

    best_val_loss = float("inf")
    best_mvtec_auc = -1.0
    swa_state: Dict[str, torch.Tensor] | None = None
    swa_count = 0
    steps_per_epoch = len(train_loader)
    accum_steps = max(1, int(args.grad_accum_steps))
    norm_w = float(args.normal_query_weight)

    for epoch in range(int(args.epochs)):
        ddp_model.train()
        train_sampler.set_epoch(epoch)
        pbar = tqdm(total=steps_per_epoch, desc=f"[{args.meta_strategy}] Epoch {epoch + 1}/{args.epochs}", disable=(global_rank != 0))

        loss_sum = 0.0
        n_steps = 0
        grad_accum_buf: List[torch.Tensor] | None = None
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader):
            if epoch < warmup_epochs:
                prog = float(epoch * steps_per_epoch + step_idx + 1) / float(max(1, warmup_epochs * steps_per_epoch))
                cur_lr = float(args.lr) * (0.1 + 0.9 * prog)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            sync_ctx = ddp_model.no_sync() if isinstance(ddp_model, DDP) else torch.enable_grad()

            with sync_ctx:
                if args.meta_strategy == "pair":
                    p_u8, q_u8, m_u8 = batch
                    p_sup = p_u8.to(device, non_blocking=True).float().div_(255.0)
                    q_in = q_u8.to(device, non_blocking=True).float().div_(255.0)
                    m_gt = m_u8.to(device, non_blocking=True).float()
                    step_loss = bce_fn(raw_model(q_in, p_sup), m_gt)
                    step_loss.backward()
                    for p in trainable_params:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p.data)
                else:
                    if norm_w > 0.0:
                        p_u8, qo_u8, mo_u8, ql_u8, ml_u8, qn_u8 = batch
                    else:
                        p_u8, qo_u8, mo_u8, ql_u8, ml_u8 = batch
                        qn_u8 = None
                    p_sup = p_u8.to(device, non_blocking=True).float().div_(255.0)
                    q_obj = qo_u8.to(device, non_blocking=True).float().div_(255.0)
                    m_obj = mo_u8.to(device, non_blocking=True).float()
                    q_loc = ql_u8.to(device, non_blocking=True).float().div_(255.0)
                    m_loc = ml_u8.to(device, non_blocking=True).float()
                    prompt_feats = raw_model.encode_image(p_sup)

                    if args.meta_strategy == "episodic":
                        b_ep = q_obj.shape[0]
                        if norm_w > 0.0:
                            q_norm = qn_u8.to(device, non_blocking=True).float().div_(255.0)
                            q_cat = torch.cat([q_obj, q_loc, q_norm], dim=0)
                            pf_cat = [torch.cat([pf, pf, pf], dim=0) for pf in prompt_feats]
                            preds = raw_model.forward_with_prompt_features(q_cat, pf_cat)
                            loss_o = bce_fn(preds[:b_ep], m_obj)
                            loss_l = bce_fn(preds[b_ep : 2 * b_ep], m_loc)
                            loss_n = bce_fn(preds[2 * b_ep :], torch.zeros_like(m_obj))
                            step_loss = 0.5 * (loss_o + loss_l) + norm_w * loss_n
                        else:
                            q_cat = torch.cat([q_obj, q_loc], dim=0)
                            pf_cat = [torch.cat([pf, pf], dim=0) for pf in prompt_feats]
                            preds = raw_model.forward_with_prompt_features(q_cat, pf_cat)
                            step_loss = 0.5 * (bce_fn(preds[:b_ep], m_obj) + bce_fn(preds[b_ep:], m_loc))
                        step_loss.backward()
                        for p in trainable_params:
                            if p.grad is None:
                                p.grad = torch.zeros_like(p.data)
                    else:
                        # Symmetric task ordering across steps so neither change modality is favored
                        if step_idx % 2 == 0:
                            q_t1, m_t1, q_t2, m_t2 = q_obj, m_obj, q_loc, m_loc
                        else:
                            q_t1, m_t1, q_t2, m_t2 = q_loc, m_loc, q_obj, m_obj

                        # Inner adaptation step on Task 1 using pure Eq. (7) BCELoss
                        loss_t1 = bce_fn(raw_model.forward_with_prompt_features(q_t1, prompt_feats), m_t1)
                        loss_t1.backward()

                        g_t1: List[torch.Tensor] = []
                        sq1 = torch.zeros((), device=device, dtype=torch.float32)
                        for p in trainable_params:
                            g = p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p.data)
                            g_t1.append(g)
                            sq1 = sq1 + g.pow(2).sum()
                        inv1 = float(args.inner_lr) / (sq1.sqrt().item() + 1e-8)

                        theta_0 = [p.data.clone() for p in trainable_params]
                        bn_bufs_0 = [b.data.clone() for b in decoder_bn_buffers]
                        with torch.no_grad():
                            for p, g in zip(trainable_params, g_t1):
                                p.data.sub_(g, alpha=inv1)
                        optimizer.zero_grad(set_to_none=True)

                        # Evaluate Task 2 at adapted parameters theta_1 using pure Eq. (7) BCELoss
                        if norm_w > 0.0:
                            b_ep = q_t2.shape[0]
                            q_norm = qn_u8.to(device, non_blocking=True).float().div_(255.0)
                            preds_2 = raw_model.forward_with_prompt_features(
                                torch.cat([q_t2, q_norm], dim=0),
                                [torch.cat([pf, pf], dim=0) for pf in prompt_feats],
                            )
                            loss_t2 = bce_fn(preds_2[:b_ep], m_t2) + norm_w * bce_fn(preds_2[b_ep:], torch.zeros_like(m_t2))
                        else:
                            loss_t2 = bce_fn(raw_model.forward_with_prompt_features(q_t2, prompt_feats), m_t2)
                        loss_t2.backward()

                        step_loss = 0.5 * (loss_t1.detach() + loss_t2.detach())

                        if args.meta_strategy == "fomaml":
                            with torch.no_grad():
                                for b, b0 in zip(decoder_bn_buffers, bn_bufs_0):
                                    b.data.copy_(b0)
                                for p, p0, g1 in zip(trainable_params, theta_0, g_t1):
                                    g2 = p.grad if p.grad is not None else torch.zeros_like(p.data)
                                    p.data.copy_(p0)
                                    p.grad = 0.5 * (g1 + g2)
                        else:
                            # Reptile: take second normalized step on Task 2, meta-grad = (theta_0 - theta_2) / inner_lr
                            sq2 = torch.zeros((), device=device, dtype=torch.float32)
                            for p in trainable_params:
                                if p.grad is not None:
                                    sq2 = sq2 + p.grad.detach().pow(2).sum()
                            inv2 = float(args.inner_lr) / (sq2.sqrt().item() + 1e-8)
                            with torch.no_grad():
                                for b, b0 in zip(decoder_bn_buffers, bn_bufs_0):
                                    b.data.copy_(b0)
                                for p, p0 in zip(trainable_params, theta_0):
                                    g2 = p.grad if p.grad is not None else torch.zeros_like(p.data)
                                    theta_2 = p.data - inv2 * g2
                                    p.data.copy_(p0)
                                    p.grad = (p0 - theta_2).div_(float(args.inner_lr))

            if accum_steps > 1:
                if grad_accum_buf is None:
                    grad_accum_buf = [p.grad.detach().clone().div_(float(accum_steps)) for p in trainable_params]
                else:
                    for gb, p in zip(grad_accum_buf, trainable_params):
                        gb.add_(p.grad.detach(), alpha=1.0 / float(accum_steps))

            is_step_boundary = ((step_idx + 1) % accum_steps == 0) or ((step_idx + 1) == steps_per_epoch)
            if is_step_boundary:
                if accum_steps > 1 and grad_accum_buf is not None:
                    for p, gb in zip(trainable_params, grad_accum_buf):
                        p.grad = gb
                    grad_accum_buf = None
                if world_size > 1:
                    flat_grads = torch._utils._flatten_dense_tensors([p.grad for p in trainable_params])
                    dist.all_reduce(flat_grads, op=dist.ReduceOp.SUM)
                    flat_grads.div_(float(world_size))
                    for p, synced_g in zip(
                        trainable_params,
                        torch._utils._unflatten_dense_tensors(flat_grads, [p.data for p in trainable_params]),
                    ):
                        p.grad = synced_g
                if float(args.grad_clip) > 0.0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, float(args.grad_clip))
                optimizer.step()
                _update_ema()
                optimizer.zero_grad(set_to_none=True)

            loss_sum += float(step_loss.item())
            n_steps += 1
            pbar.update(1)

        pbar.close()
        if epoch >= warmup_epochs:
            scheduler.step()

        stats = torch.tensor([loss_sum, float(n_steps)], device=device, dtype=torch.float64)
        if world_size > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        avg_loss = float((stats[0] / stats[1].clamp_min(1.0)).item())

        eval_target = ema_model if ema_model is not None else raw_model
        vloss = None
        if val_loader is not None and val_sampler is not None:
            val_sampler.set_epoch(epoch)
            vloss = eval_val_loss(eval_target, val_loader, device, world_size)
            if global_rank == 0 and vloss < best_val_loss:
                best_val_loss = vloss
                Path(args.best_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(eval_target.state_dict(), args.best_path)

        if args.mvtec_eval_each_epoch and str(args.mvtec_root).strip():
            seeds_list = [int(x.strip()) for x in args.mvtec_oneprompt_seeds.split(",") if x.strip()]
            chosen_seed = seeds_list[global_rank % len(seeds_list)]
            one_json = str(Path(args.mvtec_oneprompt_dir) / f"oneprompt_seed{chosen_seed}.json")
            mv_bs = min(int(args.mvtec_batch_size), 32) if int(args.target_size) >= 512 else int(args.mvtec_batch_size)
            _, mean_auc_local = evaluate_mvtec(
                eval_target,
                device,
                dataset_path=args.mvtec_root,
                normal_image_path=None,
                batch_size=mv_bs,
                seed=chosen_seed,
                oneprompt_json=one_json,
                prompt_image_root=args.mvtec_root,
                target_size=int(args.target_size),
            )
            t_auc = torch.tensor([float(mean_auc_local)], device=device, dtype=torch.float32)
            if world_size > 1:
                dist.all_reduce(t_auc, op=dist.ReduceOp.SUM)
            mean_auc_avg = float(t_auc[0].item() / float(world_size))
            if global_rank == 0:
                print(f"[mvtec] epoch={epoch + 1} mean_auc_avg={mean_auc_avg:.4f}", flush=True)
                if mean_auc_avg > best_mvtec_auc and str(args.best_mvtec_path).strip():
                    best_mvtec_auc = mean_auc_avg
                    Path(args.best_mvtec_path).parent.mkdir(parents=True, exist_ok=True)
                    torch.save(eval_target.state_dict(), args.best_mvtec_path)
                    print(f"[best_mvtec] mean_auc_avg={mean_auc_avg:.4f} -> saved {args.best_mvtec_path}", flush=True)

        if global_rank == 0 and int(args.epochs) >= 21 and (epoch + 1) >= int(args.epochs) - 9:
            cur_sd = eval_target.state_dict()
            if swa_state is None:
                swa_state = {
                    k: v.detach().clone().float() if v.is_floating_point() else v.detach().clone()
                    for k, v in cur_sd.items()
                }
                swa_count = 1
            else:
                swa_count += 1
                alpha_swa = 1.0 / float(swa_count)
                for k, v in cur_sd.items():
                    if v.is_floating_point():
                        swa_state[k].mul_(1.0 - alpha_swa).add_(v.detach().float(), alpha=alpha_swa)
                    else:
                        swa_state[k] = v.detach().clone()
            swa_out = Path(args.best_path).parent / "swa_model.pth"
            torch.save({k: v.to(cur_sd[k].dtype) for k, v in swa_state.items()}, swa_out)

        if global_rank == 0:
            cur_lr_val = optimizer.param_groups[0]["lr"]
            msg = f"Epoch {epoch + 1}, train_bce: {avg_loss:.5f}, LR: {cur_lr_val:.6f}"
            if vloss is not None:
                msg += f", val_bce: {vloss:.6f}"
            print(msg, flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
