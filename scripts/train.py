"""
Training script for SeaSlice and lightweight baselines.
Designed for clear live console visualization in a PowerShell window + JSON/TensorBoard logging.
"""
import argparse
import copy
import csv
import json
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.common import build_model
from seaslice.data import PAIRED_SPLITS, MultiPairedDataset, PairedDataset
from seaslice.losses import VGG19PerceptualLoss, ssim_loss, total_loss, total_loss_pro
from seaslice.metrics import calc_mse_u8, calc_psnr, calc_ssim, tensor_to_uint8


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _atomic_save(obj, path: str):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def update_ema(ema_net, net, decay: float = 0.995):
    for p_ema, p in zip(ema_net.parameters(), net.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)
    for b_ema, b in zip(ema_net.buffers(), net.buffers()):
        b_ema.copy_(b)


EXPLORATORY_MODELS = (
    "v6_wavelet_hvi",
    "v7_implicit_spectral_hyper",
    "v8_neural_lut_strip",
    "v9_omni_wavelet_lut",
    "v10_recurrent_unshuffle",
    "v11_orthophys",
    "v11_no_ortho",
    "v12_closedloop_ortho",
    "v13_fast_closedloop_ortho",
    "v14_spectral_closedloop_ortho",
    "v15_turbo_spectral_ortho",
    "v16_p",
    "v16_e",
    "v17_e",
    "v18_p", "v18_e",
    "wwe_local",
    "wwe_width16",
    "external_sfg", "external_aqua", "external_phaseformer", "external_cdf", "external_fdce",
    "v16_p_no_feedback", "v16_e_no_feedback",
    "v16_p_no_preview", "v16_e_no_preview",
    "v16_p_generic", "v16_e_generic",
    "v16_p_no_ortho", "v16_e_no_ortho",
)


def _resolve_amp_dtype(amp_flag: str, dev: str) -> torch.dtype:
    if dev != "cuda" or amp_flag == "fp32":
        return torch.float32
    if amp_flag == "bf16":
        return torch.bfloat16
    if amp_flag == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def gpu_augment_batch(inp: torch.Tensor, gt: torch.Tensor, size: int, crop_p: float):
    """Fast GPU-native uint8->float32 normalization + sharp random crop + per-sample D4 augmentation."""
    inp_f = inp.float().div_(255.0)
    gt_f = gt.float().div_(255.0)
    b, _, h, w = inp_f.shape

    if h > size or w > size:
        out_i, out_g = [], []
        min_s = max(size, int(round(min(h, w) * 0.85)))
        if min_s >= min(h, w):
            min_s = min(h, w) - 1
        do_crop = torch.rand(b, device=inp_f.device) < crop_p
        for idx in range(b):
            xi = inp_f[idx : idx + 1]
            yi = gt_f[idx : idx + 1]
            if bool(do_crop[idx].item()) and min(h, w) > min_s:
                cw = int(torch.randint(min_s, min(h, w) + 1, (1,)).item())
                top = int(torch.randint(0, h - cw + 1, (1,)).item())
                left = int(torch.randint(0, w - cw + 1, (1,)).item())
                xi = F.interpolate(xi[:, :, top : top + cw, left : left + cw], size=(size, size), mode="bilinear", align_corners=False)
                yi = F.interpolate(yi[:, :, top : top + cw, left : left + cw], size=(size, size), mode="bilinear", align_corners=False)
            else:
                xi = F.interpolate(xi, size=(size, size), mode="area")
                yi = F.interpolate(yi, size=(size, size), mode="area")
            out_i.append(xi[0])
            out_g.append(yi[0])
        inp_f = torch.stack(out_i, dim=0)
        gt_f = torch.stack(out_g, dim=0)

    # Per-sample D4 orientation (rot90 + hflip)
    ks = torch.randint(0, 4, (b,)).tolist()
    flips = (torch.rand(b) < 0.5).tolist()
    aug_i, aug_g = [], []
    for idx in range(b):
        xi, yi = inp_f[idx], gt_f[idx]
        k = ks[idx]
        if k:
            xi = torch.rot90(xi, k, dims=(1, 2))
            yi = torch.rot90(yi, k, dims=(1, 2))
        if flips[idx]:
            xi = torch.flip(xi, dims=(2,))
            yi = torch.flip(yi, dims=(2,))
        aug_i.append(xi)
        aug_g.append(yi)
    return torch.stack(aug_i, dim=0).contiguous(), torch.stack(aug_g, dim=0).contiguous()


@torch.inference_mode()
def evaluate_paired_fast(net, loader, dev: str, eval_size: int = 0, amp_dtype: torch.dtype = torch.float16,
                         per_image=None):
    """Fast GPU PSNR + GPU SSIM (+ Stage-1 J_phys PSNR) supporting batched validation."""
    net.eval()
    if dev == "cuda":
        torch.cuda.empty_cache()
    psnrs, ssims, phys_psnrs = [], [], []
    use_amp = False
    for inp, gt, _ in loader:
        inp = inp.to(dev, non_blocking=True)
        gt = gt.to(dev, non_blocking=True)
        if inp.dtype == torch.uint8:
            inp = inp.float().div_(255.0)
            gt = gt.float().div_(255.0)
        if eval_size > 0 and inp.shape[-2:] != (eval_size, eval_size):
            inp = F.interpolate(inp, size=(eval_size, eval_size), mode="bilinear", align_corners=False)
            gt = F.interpolate(gt, size=(eval_size, eval_size), mode="bilinear", align_corners=False)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            out, aux = net(inp)
        pred = out.float().clamp(0.0, 1.0)
        mse = ((pred - gt) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-10)
        psnrs.extend((10.0 * torch.log10(1.0 / mse)).tolist())
        ssims.extend((1.0 - ssim_loss(pred, gt, per_image=True)).tolist())
        if "j_phys" in aux:
            jp = aux["j_phys"].float().clamp(0.0, 1.0)
            pmse = ((jp - gt) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-10)
            phys_psnrs.extend((10.0 * torch.log10(1.0 / pmse)).tolist())
    val_phys = float(np.mean(phys_psnrs)) if phys_psnrs else None
    if per_image is not None:
        per_image.extend(psnrs)
    return float(np.mean(psnrs)), float(np.mean(ssims)), val_phys


@torch.inference_mode()
def evaluate_paired_exact(net, loader, dev: str, eval_size: int = 0, amp_dtype: torch.dtype = torch.float16):
    """Exact uint8 skimage PSNR + SSIM + MSE for final test reporting."""
    net.eval()
    if dev == "cuda":
        torch.cuda.empty_cache()
    psnrs, ssims, mses = [], [], []
    use_amp = False
    for inp, gt, _ in loader:
        inp = inp.to(dev, non_blocking=True)
        if eval_size > 0 and inp.shape[-2:] != (eval_size, eval_size):
            inp = F.interpolate(inp, size=(eval_size, eval_size), mode="bilinear", align_corners=False)
            gt = F.interpolate(gt, size=(eval_size, eval_size), mode="bilinear", align_corners=False)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            out, _ = net(inp)
        pred_u8 = tensor_to_uint8(out[0])
        gt_u8 = tensor_to_uint8(gt[0])
        psnrs.append(calc_psnr(pred_u8, gt_u8))
        ssims.append(calc_ssim(pred_u8, gt_u8))
        mses.append(calc_mse_u8(pred_u8, gt_u8))
    return float(np.mean(psnrs)), float(np.mean(ssims)), float(np.mean(mses))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        default="seaslice",
        choices=[
            "seaslice",
            "seaslice_pro",
            *EXPLORATORY_MODELS,
            "simplified",
            "full_t",
            "affine",
            "tiny_unet",
            "shallow_uwnet",
        ],
    )
    ap.add_argument("--dataset", default="uieb", choices=list(PAIRED_SPLITS.keys()) + ["all5"])
    ap.add_argument("--samples_per_domain", type=int, default=1200)
    ap.add_argument("--c", type=int, default=32)
    ap.add_argument("--c_ref", type=int, default=32)
    ap.add_argument("--n_steps", type=int, default=1)
    ap.add_argument("--grid_size", type=int, default=16)
    ap.add_argument("--grid_depth", type=int, default=8)
    ap.add_argument("--scan_mode", default="none", choices=["mip_desc", "mip_asc", "raster", "bidir", "none"])
    ap.add_argument("--no_residual", action="store_true")
    ap.add_argument("--no_gain_gate", action="store_true")
    ap.add_argument("--use_vgg", action="store_true")
    ap.add_argument("--vgg_half", action="store_true")
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--drop_path", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=None)
    ap.add_argument("--mixup_prob", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--val_bs", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--aug_size", type=int, default=0)
    ap.add_argument("--eval_size", type=int, default=0)
    ap.add_argument("--gpu_aug", action="store_true")
    ap.add_argument("--amp_dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--resume", default=None)
    ap.add_argument("--auto_resume", action="store_true")
    ap.add_argument("--save_ckpt_every", type=int, default=5)
    ap.add_argument("--val_every", type=int, default=10)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--audit_val", action="store_true", default=argparse.SUPPRESS,
                    help="Additionally record a second EMA selection excluding train/val duplicates.")
    ap.add_argument("--validation_only", action="store_true", default=argparse.SUPPRESS,
                    help="Select audited EMA on validation only. Never construct a test loader.")
    ap.add_argument("--out_dir", required=True)
    return ap.parse_args()


def main():
    args = parse_args()
    if args.model.startswith(("v18_", "external_")) and not getattr(args, "validation_only", False):
        raise ValueError("Pilot training requires --validation_only and --audit_val")
    if getattr(args, "validation_only", False) and (
            args.dataset == "all5" or not getattr(args, "audit_val", False)):
        raise ValueError("--validation_only requires --audit_val and a single domain")
    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.94, 0)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = os.environ.get("SEASLICE_FOURIER") != "matrix"
        torch.backends.cudnn.allow_tf32 = True
    amp_dtype = _resolve_amp_dtype(args.amp_dtype, dev)
    use_amp = dev == "cuda" and amp_dtype != torch.float32
    use_scaler = dev == "cuda" and amp_dtype == torch.float16
    is_pro_family = (args.model == "seaslice_pro") or (args.model in EXPLORATORY_MODELS)

    with open(os.path.join(args.out_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    snap_dir = os.path.join(args.out_dir, "code_snapshot")
    os.makedirs(snap_dir, exist_ok=True)
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for rel in ("model.py", "pro_model.py", "exp_models.py", "v16.py", "v18.py", "controls.py", "losses.py", "data.py", "fourier.py"):
        src_p = os.path.join(root_dir, "seaslice", rel)
        if os.path.exists(src_p):
            shutil.copy2(src_p, os.path.join(snap_dir, rel))

    for rel in ("scripts/common.py", "scripts/train.py", "baselines/wwe_adapter.py",
                "baselines/wwe_official/model.py"):
        if rel.startswith("baselines/") and not args.model.startswith("wwe_"):
            continue
        shutil.copy2(os.path.join(root_dir, rel), os.path.join(snap_dir, rel.replace("/", "_")))
    if args.model.startswith("external_"):
        for filename in ("pinned_uie.py", "sources.json"):
            shutil.copy2(os.path.join(root_dir, "baselines", filename), snap_dir)
    cache = not args.no_cache
    sharp = is_pro_family
    val_bs = max(1, args.val_bs) if (args.eval_size > 0 or args.dataset == "all5") else 1
    if args.dataset == "all5":
        eval_sz = args.eval_size if args.eval_size > 0 else args.size
        train_ds = MultiPairedDataset(
            train=True,
            size=args.size,
            eval_size=eval_sz,
            gpu_aug=args.gpu_aug,
            aug_size=args.aug_size if args.aug_size > 0 else args.size,
            return_u8=args.gpu_aug,
            samples_per_domain=args.samples_per_domain,
        )
        val_ds = MultiPairedDataset(
            train=False,
            size=args.size,
            eval_size=eval_sz,
            return_u8=(val_bs > 1),
        )
        test_ds = None
    else:
        train_inp, train_gt = PAIRED_SPLITS[args.dataset]["train"]
        val_inp, val_gt = PAIRED_SPLITS[args.dataset]["val"]
        train_ds = PairedDataset(
            train_inp, train_gt, train=True, size=args.size, cache_in_ram=cache,
            preserve_sharp=sharp, gpu_aug=args.gpu_aug, aug_size=args.aug_size, return_u8=args.gpu_aug,
        )
        val_ds = PairedDataset(
            val_inp, val_gt, train=False, cache_in_ram=cache, eval_size=args.eval_size,
            return_u8=(val_bs > 1),
        )
        test_ds = None
        if not getattr(args, "validation_only", False):
            test_ds = PairedDataset(*PAIRED_SPLITS[args.dataset]["test"], train=False,
                                    cache_in_ram=False, eval_size=args.eval_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(dev == "cuda"),
        persistent_workers=(args.num_workers > 0),
        drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=val_bs, shuffle=False, num_workers=0, pin_memory=(dev == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0) if test_ds is not None else None

    dp = args.drop_path if args.drop_path is not None else (0.05 if is_pro_family else 0.0)
    wd = args.weight_decay if args.weight_decay is not None else 1e-4

    net = build_model(
        args.model,
        c=args.c,
        c_ref=args.c_ref,
        grid_size=args.grid_size,
        grid_depth=args.grid_depth,
        scan_mode=args.scan_mode,
        use_residual=not args.no_residual,
        use_gain_gate=not args.no_gain_gate,
        drop_path=dp,
        n_steps=args.n_steps,
    ).to(dev)
    ema_net = copy.deepcopy(net).eval()
    if args.resume:
        rckpt = torch.load(args.resume, map_location=dev, weights_only=False)
        sd = rckpt["ema"] if "ema" in rckpt else rckpt["model"]
        missing, unexpected = net.load_state_dict(sd, strict=False)
        ema_net.load_state_dict(sd, strict=False)
        if missing or unexpected:
            print(f"[resume strict=False] missing={missing}, unexpected={unexpected}", flush=True)
    for p in ema_net.parameters():
        p.requires_grad_(False)

    vgg_fn = VGG19PerceptualLoss(half_res=args.vgg_half).to(dev) if (args.use_vgg or is_pro_family) else None

    n_params = sum(p.numel() for p in net.parameters())
    # PyTorch 2.4 fused AdamW rejects some channels-last gradient strides.
    use_foreach = dev == "cuda" and os.getenv("SEASLICE_ADAMW") == "foreach"
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=wd,
                            fused=(dev == "cuda" and not use_foreach), foreach=use_foreach)
    print("AdamW implementation:", "foreach" if use_foreach else "fused" if dev == "cuda" else "single")
    w_ep = min(max(0, args.warmup_epochs), max(0, args.epochs - 1))
    if w_ep > 0:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=w_ep)
        cos_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs - w_ep, eta_min=1e-6)
        sched = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warmup_sched, cos_sched], milestones=[w_ep])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    writer = SummaryWriter(log_dir=os.path.join(args.out_dir, "tb"))
    log_path = os.path.join(args.out_dir, "train.log")

    def log_msg(msg: str):
        tqdm.write(msg)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(msg + "\n")

    log_msg(
        f"=== Run: {os.path.basename(args.out_dir)} | model={args.model} | ds={args.dataset} "
        f"| params={n_params/1e3:.2f}K | train={len(train_ds)} val={len(val_ds)} | epochs={args.epochs} "
        f"| amp={str(amp_dtype).replace('torch.', '')} gpu_aug={args.gpu_aug} val_bs={val_bs} ==="
    )

    best_psnr = -1.0
    best_ssim = 0.0
    best_ssim_only = 0.0
    best_epoch = 0
    best_ssim_epoch = 0
    start_epoch = 1
    prev_elapsed = 0.0
    audit_mask = None
    audit_best = -float("inf")
    if getattr(args, "audit_val", False):
        if args.dataset == "all5":
            raise ValueError("Audit selection requires an individual domain.")
        with open(os.path.join(root_dir, "refine-logs/audit_20261215/overlap_256.csv"),
                  encoding="utf-8-sig") as f:
            excluded = {r["image"] for r in csv.DictReader(f)
                        if r["dataset"] == args.dataset and r["split"] == "val"}
        audit_mask = np.array([name not in excluded for _, _, name in val_ds.pairs])
        assert audit_mask.any() and (~audit_mask).sum() == len(excluded)

    ckpt_path = os.path.join(args.out_dir, "checkpoint.pt")
    if args.auto_resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        net.load_state_dict(ck["model"])
        ema_net.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if use_scaler and "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck["epoch"]) + 1
        audit_best = ck.get("audit_best", audit_best)
        best_psnr = float(ck.get("best_psnr", -1.0))
        best_ssim = float(ck.get("best_ssim", 0.0))
        best_ssim_only = float(ck.get("best_ssim_only", 0.0))
        best_epoch = int(ck.get("best_epoch", 0))
        best_ssim_epoch = int(ck.get("best_ssim_epoch", 0))
        prev_elapsed = float(ck.get("elapsed_sec", 0.0))
        log_msg(f"=== AUTO-RESUMED from {ckpt_path} at Ep {start_epoch}/{args.epochs} (best={best_psnr:.2f}@{best_epoch}) ===")

    t_start = time.time() - prev_elapsed
    crop_p = 0.35 if args.dataset == "all5" else (0.50 if len(train_ds) < 1500 else 0.25)

    epoch_bar = tqdm(range(start_epoch, args.epochs + 1), desc=f"{os.path.basename(args.out_dir)}", unit="ep", ncols=105)
    for ep in epoch_bar:
        net.train()
        ep_t0 = time.time()
        loss_sum, l1_sum, n_steps = 0.0, 0.0, 0
        batch_bar = tqdm(train_loader, desc=f"Ep {ep}/{args.epochs}", leave=False, ncols=95)
        accum = max(1, args.grad_accum)
        opt.zero_grad(set_to_none=True)
        for bi, (inp, gt, _) in enumerate(batch_bar):
            inp = inp.to(dev, non_blocking=True)
            gt = gt.to(dev, non_blocking=True)
            if args.gpu_aug:
                inp, gt = gpu_augment_batch(inp, gt, size=args.size, crop_p=crop_p)
            mixed = False
            if args.mixup_prob > 0 and random.random() < args.mixup_prob:
                lam = float(np.random.beta(0.4, 0.4))
                perm = torch.randperm(inp.shape[0], device=dev)
                inp = lam * inp + (1.0 - lam) * inp[perm]
                gt = lam * gt + (1.0 - lam) * gt[perm]
                mixed = True
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                pred, aux = net(inp)
                if is_pro_family or vgg_fn is not None:
                    loss, stats = total_loss_pro(inp, pred, aux, gt=gt, vgg_fn=vgg_fn, mixed=mixed)
                else:
                    loss, stats = total_loss(inp, pred, aux, gt=gt)
            if use_scaler:
                scaler.scale(loss / accum).backward()
                if (bi + 1) % accum == 0 or (bi + 1) == len(train_loader):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    update_ema(ema_net, net, decay=0.996)
            else:
                (loss / accum).backward()
                if (bi + 1) % accum == 0 or (bi + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    update_ema(ema_net, net, decay=0.996)

            loss_sum += stats["total"]
            l1_sum += stats.get("l1", stats["total"])
            n_steps += 1
            batch_bar.set_postfix(loss=f"{stats['total']:.4f}", l1=f"{stats.get('l1', 0):.4f}")

        sched.step()
        avg_loss = loss_sum / max(1, n_steps)
        avg_l1 = l1_sum / max(1, n_steps)
        lr_now = sched.get_last_lr()[0]
        writer.add_scalar("train/loss", avg_loss, ep)
        writer.add_scalar("train/l1", avg_l1, ep)
        writer.add_scalar("train/lr", lr_now, ep)

        val_psnr, val_ssim, val_phys = None, None, None
        if ep == 1 or ep % args.val_every == 0 or ep == args.epochs:
            scores = [] if audit_mask is not None else None
            val_psnr, val_ssim, val_phys = evaluate_paired_fast(
                ema_net, val_loader, dev, eval_size=args.eval_size, amp_dtype=amp_dtype, per_image=scores
            )
            if scores is not None:
                audit = float(np.mean(np.asarray(scores)[audit_mask]))
                writer.add_scalar("audit/val_psnr", audit, ep)
                if audit > audit_best:
                    audit_best = audit
                    _atomic_save(dict(ema=ema_net.state_dict(), args=vars(args), epoch=ep,
                                      val_psnr=audit, retained=int(audit_mask.sum())),
                                 os.path.join(args.out_dir, "best_audit.pt"))
            writer.add_scalar("val/psnr", val_psnr, ep)
            writer.add_scalar("val/ssim", val_ssim, ep)
            if val_phys is not None:
                writer.add_scalar("val/phys_psnr", val_phys, ep)
            if val_psnr > best_psnr:
                best_psnr, best_ssim, best_epoch = val_psnr, val_ssim, ep
                _atomic_save(
                    {"model": net.state_dict(), "ema": ema_net.state_dict(), "args": vars(args), "epoch": ep,
                     "val_psnr": val_psnr, "val_ssim": val_ssim, "val_phys_psnr": val_phys},
                    os.path.join(args.out_dir, "best.pt"),
                )
            if val_ssim > best_ssim_only:
                best_ssim_only, best_ssim_epoch = val_ssim, ep
                _atomic_save(
                    {"model": net.state_dict(), "ema": ema_net.state_dict(), "args": vars(args), "epoch": ep,
                     "val_psnr": val_psnr, "val_ssim": val_ssim, "val_phys_psnr": val_phys},
                    os.path.join(args.out_dir, "best_ssim.pt"),
                )

        elapsed = time.time() - t_start
        eta_min = (elapsed / ep) * (args.epochs - ep) / 60.0
        epoch_bar.set_postfix(
            loss=f"{avg_loss:.4f}",
            val=f"{val_psnr:.2f}" if val_psnr is not None else "-",
            best=f"{best_psnr:.2f}@{best_epoch}",
            eta=f"{eta_min:.1f}m",
        )
        if val_psnr is not None or ep % 20 == 0:
            ptxt = f" phys={val_phys:.2f}" if val_phys is not None else ""
            vtxt = f" | val_PSNR={val_psnr:.2f} val_SSIM={val_ssim:.4f}{ptxt} | best={best_psnr:.2f}@{best_epoch}" if val_psnr is not None else ""
            log_msg(f"[Ep {ep:03d}/{args.epochs}] loss={avg_loss:.4f} l1={avg_l1:.4f} lr={lr_now:.2e} dt={time.time()-ep_t0:.1f}s{vtxt}")

        status = {
            "epoch": ep,
            "epochs": args.epochs,
            "train_loss": round(avg_loss, 5),
            "train_l1": round(avg_l1, 5),
            "val_psnr": round(val_psnr, 3) if val_psnr is not None else None,
            "val_ssim": round(val_ssim, 4) if val_ssim is not None else None,
            "val_phys_psnr": round(val_phys, 3) if val_phys is not None else None,
            "best_val_psnr": round(best_psnr, 3),
            "best_val_ssim": round(best_ssim, 4),
            "best_epoch": best_epoch,
            "best_ssim_only": round(best_ssim_only, 4),
            "best_ssim_epoch": best_ssim_epoch,
            "elapsed_min": round(elapsed / 60.0, 2),
            "eta_min": round(eta_min, 2),
        }
        with open(os.path.join(args.out_dir, "status.json"), "w", encoding="utf-8") as sf:
            json.dump(status, sf, indent=2)

        if args.save_ckpt_every > 0 and (ep % args.save_ckpt_every == 0 or ep == args.epochs):
            ck_payload = {
                "model": net.state_dict(),
                "ema": ema_net.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": ep,
                "best_psnr": best_psnr,
                "best_ssim": best_ssim,
                "best_ssim_only": best_ssim_only,
                "best_epoch": best_epoch,
                "best_ssim_epoch": best_ssim_epoch,
                "elapsed_sec": elapsed,
                "args": vars(args),
            }
            if audit_mask is not None:
                ck_payload["audit_best"] = audit_best
            if use_scaler:
                ck_payload["scaler"] = scaler.state_dict()
            _atomic_save(ck_payload, ckpt_path)

        if args.patience > 0 and ep >= args.epochs // 2 and (ep - best_epoch) >= args.patience:
            log_msg(f"=== Early stopping at Ep {ep} (no val_PSNR gain since Ep {best_epoch}, patience={args.patience}) ===")
            break

    _atomic_save(
        {"model": net.state_dict(), "ema": ema_net.state_dict(), "args": vars(args), "epoch": args.epochs},
        os.path.join(args.out_dir, "last.pt"),
    )

    if getattr(args, "validation_only", False):
        selected = torch.load(os.path.join(args.out_dir, "best_audit.pt"),
                              map_location="cpu", weights_only=True)
        result = dict(model=args.model, dataset=args.dataset, seed=args.seed,
                      validation_only=True, audit_epoch=selected["epoch"],
                      audit_val_psnr=selected["val_psnr"], retained_val=selected["retained"],
                      total_min=round((time.time() - t_start) / 60, 2))
        with open(os.path.join(args.out_dir, "VALIDATED.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        log_msg(f"Validation only complete {result}")
        writer.close()
        return

    # Final in-domain test evaluation with best checkpoint (exact skimage metrics)
    best_ckpt = torch.load(os.path.join(args.out_dir, "best.pt"), map_location=dev, weights_only=False)
    ema_net.load_state_dict(best_ckpt["ema"])
    per_dataset = None
    if args.dataset == "all5":
        eval_sz = args.eval_size if args.eval_size > 0 else args.size
        per_dataset = {}
        for k in PAIRED_SPLITS:
            ti, tg = PAIRED_SPLITS[k]["test"]
            tl = DataLoader(PairedDataset(ti, tg, train=False, cache_in_ram=False, eval_size=eval_sz), batch_size=1, shuffle=False)
            kp, ks, km = evaluate_paired_exact(ema_net, tl, dev, eval_size=eval_sz, amp_dtype=amp_dtype)
            per_dataset[k] = {"psnr": round(kp, 4), "ssim": round(ks, 4), "mse": round(km, 3)}
        test_psnr = float(np.mean([v["psnr"] for v in per_dataset.values()]))
        test_ssim = float(np.mean([v["ssim"] for v in per_dataset.values()]))
        test_mse = float(np.mean([v["mse"] for v in per_dataset.values()]))
    else:
        test_psnr, test_ssim, test_mse = evaluate_paired_exact(
            ema_net, test_loader, dev, eval_size=args.eval_size, amp_dtype=amp_dtype
        )
    total_min = (time.time() - t_start) / 60.0
    done_info = {
        "run": os.path.basename(args.out_dir),
        "model": args.model,
        "dataset": args.dataset,
        "params": n_params,
        "best_epoch": best_epoch,
        "best_val_psnr": round(best_psnr, 3),
        "best_val_ssim": round(best_ssim, 4),
        "test_psnr": round(test_psnr, 3),
        "test_ssim": round(test_ssim, 4),
        "test_mse": round(test_mse, 3),
        "total_min": round(total_min, 2),
    }
    if per_dataset is not None:
        done_info["per_dataset"] = per_dataset
    if audit_mask is not None:
        audit_ckpt = torch.load(os.path.join(args.out_dir, "best_audit.pt"), map_location="cpu", weights_only=True)
        done_info.update(audit_epoch=audit_ckpt["epoch"], audit_val_psnr=audit_ckpt["val_psnr"],
                         retained_val=audit_ckpt["retained"])
    with open(os.path.join(args.out_dir, "DONE.json"), "w", encoding="utf-8") as df:
        json.dump(done_info, df, indent=2)
    log_msg(f"=== DONE {done_info['run']}: test_PSNR={test_psnr:.2f} test_SSIM={test_ssim:.4f} test_MSE={test_mse:.2f} ({total_min:.1f} min) ===")
    writer.close()


if __name__ == "__main__":
    main()
