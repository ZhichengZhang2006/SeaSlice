"""
Evaluation script for SeaSlice and baselines:
  - Paired datasets (PSNR, SSIM, optional LPIPS)
  - Unpaired datasets (UIQM, UCIQE)
  - Optional 9-scalar Test-Time Physics Calibration (--tta)
  - Optional visualization grid export (--save_vis N)
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.common import build_model
from seaslice.data import PAIRED_SPLITS, UNPAIRED_SPLITS, PairedDataset, UnpairedDataset
from seaslice.losses import calibrate
from seaslice.metrics import (
    LPIPSMetric,
    NIQEMetric,
    calc_entropy,
    calc_mse_u8,
    calc_psnr,
    calc_ssim,
    calc_uciqe,
    calc_uiqm,
    tensor_to_uint8,
)


def _to_rgb_tile(t: torch.Tensor, label: str, h: int, w: int, cmap: int = None) -> np.ndarray:
    arr = t.detach().float().cpu().numpy()
    if arr.shape[0] == 1:
        v = arr[0]
        lo, hi = np.percentile(v, 2), np.percentile(v, 98)
        v = np.clip((v - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        u8 = np.round(v * 255.0).astype(np.uint8)
        bgr = cv2.applyColorMap(u8, cmap if cmap is not None else cv2.COLORMAP_TURBO)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        u8 = np.round(np.clip(arr.transpose(1, 2, 0), 0.0, 1.0) * 255.0).astype(np.uint8)
        rgb = np.ascontiguousarray(u8)
    if rgb.shape[:2] != (h, w):
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    rgb = np.ascontiguousarray(rgb)
    cv2.rectangle(rgb, (0, 0), (w, 28), (20, 20, 20), -1)
    cv2.putText(rgb, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return rgb


def save_vis_grid(save_path: str, inp: torch.Tensor, out: torch.Tensor, aux: dict, gt: torch.Tensor = None):
    _, _, H, W = inp.shape
    scale = min(1.0, 384.0 / max(H, W))
    th, tw = max(64, int(round(H * scale))), max(64, int(round(W * scale)))
    tiles = [_to_rgb_tile(inp[0], "Input", th, tw)]
    if "z" in aux:
        tiles.append(_to_rgb_tile(aux["z"][0], "Range z", th, tw, cv2.COLORMAP_INFERNO))
    if "T" in aux:
        tiles.append(_to_rgb_tile(aux["T"][0], "Trans T", th, tw))
    if "B" in aux:
        tiles.append(_to_rgb_tile(aux["B"][0], "Backscatter B", th, tw))
    if "gate" in aux:
        tiles.append(_to_rgb_tile(aux["gate"][0].mean(0, keepdim=True), "Gain Gate", th, tw, cv2.COLORMAP_VIRIDIS))
    if "j_phys" in aux:
        tiles.append(_to_rgb_tile(aux["j_phys"][0].clamp(0.0, 1.0), "Stage-1 J_phys", th, tw))
    tiles.append(_to_rgb_tile(out[0], "Output", th, tw))
    if gt is not None:
        tiles.append(_to_rgb_tile(gt[0], "Reference", th, tw))
    canvas = np.concatenate(tiles, axis=1)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def load_checkpoint(ckpt_path: str, dev: str):
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    margs = ckpt["args"]
    net = build_model(
        margs["model"],
        c=margs.get("c", 32),
        c_ref=margs.get("c_ref", 32),
        grid_size=margs.get("grid_size", 16),
        grid_depth=margs.get("grid_depth", 8),
        scan_mode=margs.get("scan_mode", "none"),
        use_residual=not margs.get("no_residual", False),
        use_gain_gate=not margs.get("no_gain_gate", False),
        drop_path=0.0,
        n_steps=margs.get("n_steps", 1),
    ).to(dev)
    net.load_state_dict(ckpt["ema"] if "ema" in ckpt else ckpt["model"])
    net.eval()
    return net, margs


def eval_paired_set(net, ds_name: str, dev: str, tta: bool = False, tta_steps: int = 3,
                    lpips_fn=None, vis_dir: str = None, save_vis: int = 0, eval_size: int = 0,
                    tta_mode: str = "auto"):
    inp_d, gt_d = PAIRED_SPLITS[ds_name]["test"]
    loader = DataLoader(PairedDataset(inp_d, gt_d, train=False, cache_in_ram=False, eval_size=eval_size), batch_size=1, shuffle=False)
    psnrs, ssims, mses, lpipss, uiqms, uciqes, tta_ms = [], [], [], [], [], [], []
    is_seaslice = hasattr(net, "tt_offset") and getattr(net, "mode", "seaslice") == "seaslice"
    fast_stage1 = (tta_mode == "stage1") or (tta_mode == "auto" and bool(getattr(net, "ortho_phys", False)))

    for idx, (inp, gt, name) in enumerate(loader):
        inp = inp.to(dev)
        if eval_size > 0:
            inp = F.interpolate(inp, size=(eval_size, eval_size), mode="bilinear", align_corners=False)
            gt = F.interpolate(gt, size=(eval_size, eval_size), mode="bilinear", align_corners=False)
        if is_seaslice:
            net.tt_offset.zero_()
        if tta and is_seaslice:
            t0 = time.perf_counter()
            calibrate(net, inp, steps=tta_steps, fast_stage1=fast_stage1)
            if dev == "cuda":
                torch.cuda.synchronize()
            tta_ms.append((time.perf_counter() - t0) * 1000.0)

        with torch.inference_mode():
            out, aux = net(inp)

        pred_u8 = tensor_to_uint8(out[0])
        gt_u8 = tensor_to_uint8(gt[0])
        psnrs.append(calc_psnr(pred_u8, gt_u8))
        ssims.append(calc_ssim(pred_u8, gt_u8))
        mses.append(calc_mse_u8(pred_u8, gt_u8))
        uiqms.append(calc_uiqm(pred_u8))
        uciqes.append(calc_uciqe(pred_u8))
        if lpips_fn is not None:
            lv = lpips_fn(out, gt)
            if lv is not None:
                lpipss.append(lv)

        if vis_dir and idx < save_vis:
            save_vis_grid(os.path.join(vis_dir, ds_name, f"{os.path.splitext(name[0])[0]}.png"), inp, out, aux, gt)

    if is_seaslice:
        net.tt_offset.zero_()

    res = {
        "n": len(psnrs),
        "psnr": round(float(np.mean(psnrs)), 4),
        "ssim": round(float(np.mean(ssims)), 4),
        "mse": round(float(np.mean(mses)), 3),
        "uiqm": round(float(np.mean(uiqms)), 4),
        "uciqe": round(float(np.mean(uciqes)), 4),
    }
    if lpipss:
        res["lpips"] = round(float(np.mean(lpipss)), 4)
    if tta_ms:
        res["tta_ms_per_img"] = round(float(np.mean(tta_ms)), 2)
    return res


def eval_unpaired_set(net, ds_name: str, dev: str, tta: bool = False, tta_steps: int = 3,
                      niqe_fn=None, vis_dir: str = None, save_vis: int = 0,
                      tta_mode: str = "auto"):
    loader = DataLoader(UnpairedDataset(UNPAIRED_SPLITS[ds_name]), batch_size=1, shuffle=False)
    uiqms, uciqes, ents, niqes, tta_ms = [], [], [], [], []
    is_seaslice = hasattr(net, "tt_offset") and getattr(net, "mode", "seaslice") == "seaslice"
    fast_stage1 = (tta_mode == "stage1") or (tta_mode == "auto" and bool(getattr(net, "ortho_phys", False)))

    for idx, (inp, name) in enumerate(loader):
        inp = inp.to(dev)
        if is_seaslice:
            net.tt_offset.zero_()
        if tta and is_seaslice:
            t0 = time.perf_counter()
            calibrate(net, inp, steps=tta_steps, fast_stage1=fast_stage1)
            if dev == "cuda":
                torch.cuda.synchronize()
            tta_ms.append((time.perf_counter() - t0) * 1000.0)

        with torch.inference_mode():
            out, aux = net(inp)

        pred_u8 = tensor_to_uint8(out[0])
        uiqms.append(calc_uiqm(pred_u8))
        uciqes.append(calc_uciqe(pred_u8))
        ents.append(calc_entropy(pred_u8))
        if niqe_fn is not None:
            nv = niqe_fn(out)
            if nv is not None:
                niqes.append(nv)
        if vis_dir and idx < save_vis:
            save_vis_grid(os.path.join(vis_dir, ds_name, f"{os.path.splitext(name[0])[0]}.png"), inp, out, aux, None)

    if is_seaslice:
        net.tt_offset.zero_()

    res = {
        "n": len(uiqms),
        "uiqm": round(float(np.mean(uiqms)), 4),
        "uciqe": round(float(np.mean(uciqes)), 4),
        "entropy": round(float(np.mean(ents)), 4),
    }
    if niqes:
        res["niqe"] = round(float(np.mean(niqes)), 4)
    if tta_ms:
        res["tta_ms_per_img"] = round(float(np.mean(tta_ms)), 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--paired", nargs="*", default=["uieb", "lsui", "ufo"])
    ap.add_argument("--unpaired", nargs="*", default=["u45", "ch60"])
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--tta_mode", default="auto", choices=["auto", "full", "stage1"])
    ap.add_argument("--tta_steps", type=int, default=3)
    ap.add_argument("--lpips", action="store_true")
    ap.add_argument("--niqe", action="store_true")
    ap.add_argument("--eval_size", type=int, default=0)
    ap.add_argument("--save_vis", type=int, default=0)
    ap.add_argument("--vis_dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, margs = load_checkpoint(args.ckpt, dev)
    lpips_fn = LPIPSMetric(dev) if args.lpips else None
    niqe_fn = NIQEMetric(dev) if args.niqe else None

    summary = {"ckpt": args.ckpt, "model_args": margs, "tta": args.tta, "tta_mode": args.tta_mode, "eval_size": args.eval_size, "paired": {}, "unpaired": {}}
    for ds in args.paired:
        r = eval_paired_set(net, ds, dev, args.tta, args.tta_steps, lpips_fn, args.vis_dir, args.save_vis, args.eval_size, args.tta_mode)
        summary["paired"][ds] = r
        print(f"[paired {ds:8s} tta={str(args.tta):5s}] PSNR={r['psnr']:.3f} SSIM={r['ssim']:.4f} MSE={r['mse']:.2f} "
              f"UIQM={r['uiqm']:.3f} UCIQE={r['uciqe']:.4f}" + (f" LPIPS={r['lpips']:.4f}" if "lpips" in r else ""))
    for ds in args.unpaired:
        r = eval_unpaired_set(net, ds, dev, args.tta, args.tta_steps, niqe_fn, args.vis_dir, args.save_vis, args.tta_mode)
        summary["unpaired"][ds] = r
        print(f"[unpair {ds:8s} tta={str(args.tta):5s}] UIQM={r['uiqm']:.3f} UCIQE={r['uciqe']:.4f} Ent={r['entropy']:.3f}"
              + (f" NIQE={r['niqe']:.3f}" if "niqe" in r else ""))

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
