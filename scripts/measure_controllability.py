"""
Audit physics controllability & Stage-2 optical hijacking across trained UIEB checkpoints.

Computes two mechanistic metrics on N test images (default 20 UIEB @256):
  - ORL (Optical Residual Leakage): ||Pi_parallel(J_out - J_base)||^2 / ||J_out - J_base||^2
  - PTR (Physics Transmission Ratio): <Pi_parallel(J_out(dtheta) - J_out(0)), dJ_base> / ||dJ_base||^2
    averaged over K=5 fixed-seed random 9-scalar perturbations with ||dtheta||_inf = 0.05.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.eval import load_checkpoint
from seaslice.data import PAIRED_SPLITS, PairedDataset
from seaslice.exp_models import OrthoPhysProjector


DEFAULT_CKPTS = [
    ("tiny_v0_a4_none", "outputs/uieb_a4_none/best.pt"),
    ("pro_v4b_spectral", "outputs/versions/v4b_pro_296k_spectral_reg/uieb/best.pt"),
    ("v6_wavelet_hvi", "outputs/versions/v6_wavelet_hvi/uieb/best.pt"),
    ("v8_neural_lut", "outputs/versions/v8_neural_lut_strip/uieb/best.pt"),
    ("v9_omni", "outputs/versions/v9_omni_scratch/uieb/best.pt"),
    ("v10_recurrent", "outputs/versions/v10_recurrent_unshuffle/uieb/best.pt"),
]


def _make_proj_aux(net, aux: dict) -> dict:
    # Single-stage SeaSlice uses j_phys directly as Stage-1 base (gate applies only to refine residual)
    has_j_base = "j_base" in aux
    gate = aux["gate"] if (has_j_base and "gate" in aux) else 1.0
    return {
        "z": aux["z"],
        "T": aux["T"],
        "beta_b": aux["beta_b"],
        "j_phys": aux["j_phys"],
        "gate": gate,
    }


def audit_checkpoint(label: str, ckpt_path: str, imgs: torch.Tensor, dev: str, n_perturb: int = 5):
    net, margs = load_checkpoint(ckpt_path, dev)
    projector = OrthoPhysProjector(ridge=1e-3).to(dev)
    amp_dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    torch.manual_seed(202612)
    dthetas = []
    for _ in range(n_perturb):
        dt = torch.rand(9, device=dev) * 2.0 - 1.0
        dt = dt * (0.05 / dt.abs().max().clamp(min=1e-8))
        dthetas.append(dt)

    orls = []
    ptrs_sub = []
    ptrs_raw = []
    out_base_ratios = []

    with torch.inference_mode():
        for i in range(imgs.shape[0]):
            x = imgs[i : i + 1]
            net.tt_offset.zero_()
            with torch.amp.autocast("cuda", enabled=(dev == "cuda"), dtype=amp_dtype):
                out0, aux0 = net(x)

            j_out0 = aux0.get("j_raw", out0).float()
            j_base0 = aux0.get("j_base", aux0["j_phys"]).float()
            res = j_out0 - j_base0
            proj_state = projector.prepare(_make_proj_aux(net, aux0))

            res_norm2 = res.pow(2).sum().item()
            if res_norm2 > 1e-12:
                orl = projector.optical_energy_ratio(res, proj_state)
            else:
                orl = 0.0
            orls.append(orl)

            for dt in dthetas:
                net.tt_offset.copy_(dt)
                with torch.amp.autocast("cuda", enabled=(dev == "cuda"), dtype=amp_dtype):
                    out1, aux1 = net(x)
                j_out1 = aux1.get("j_raw", out1).float()
                j_base1 = aux1.get("j_base", aux1["j_phys"]).float()

                dj_out = j_out1 - j_out0
                dj_base = j_base1 - j_base0
                denom_raw = dj_base.pow(2).sum().item()
                if denom_raw > 1e-12:
                    par_dj_out = projector.parallel_component(dj_out, proj_state)
                    par_dj_base = projector.parallel_component(dj_base, proj_state)
                    denom_sub = par_dj_base.pow(2).sum().item()
                    ptr_raw = (par_dj_out * dj_base).sum().item() / denom_raw
                    ptr_sub = (par_dj_out * par_dj_base).sum().item() / max(denom_sub, 1e-12)
                    ptrs_raw.append(ptr_raw)
                    ptrs_sub.append(ptr_sub)
                    out_base_ratios.append((dj_out.pow(2).sum().item() / denom_raw) ** 0.5)

        net.tt_offset.zero_()

    return {
        "label": label,
        "ckpt": ckpt_path.replace("\\", "/"),
        "model": margs.get("model"),
        "params": sum(p.numel() for p in net.parameters()),
        "n_images": int(imgs.shape[0]),
        "n_perturb": n_perturb,
        "orl_mean": round(sum(orls) / max(1, len(orls)), 6),
        "orl_min": round(min(orls), 6),
        "orl_max": round(max(orls), 6),
        "ptr_sub_mean": round(sum(ptrs_sub) / max(1, len(ptrs_sub)), 6),
        "ptr_sub_min": round(min(ptrs_sub), 6),
        "ptr_sub_max": round(max(ptrs_sub), 6),
        "ptr_raw_mean": round(sum(ptrs_raw) / max(1, len(ptrs_raw)), 6),
        "ptr_raw_min": round(min(ptrs_raw), 6),
        "ptr_raw_max": round(max(ptrs_raw), 6),
        "rms_ratio_out_over_base": round(sum(out_base_ratios) / max(1, len(out_base_ratios)), 6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs=2, action="append", metavar=("LABEL", "PATH"), default=None,
                    help="Append/update specific (label, ckpt_path) into existing JSON.")
    ap.add_argument("--dataset", default="uieb")
    ap.add_argument("--n_imgs", type=int, default=20)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--out", default="outputs/controllability_audit.json")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    inp_d, gt_d = PAIRED_SPLITS[args.dataset]["test"]
    loader = DataLoader(PairedDataset(inp_d, gt_d, train=False, cache_in_ram=False, eval_size=args.size), batch_size=1, shuffle=False)
    imgs = []
    for idx, (inp, _, _) in enumerate(loader):
        if idx >= args.n_imgs:
            break
        imgs.append(F.interpolate(inp, size=(args.size, args.size), mode="bilinear", align_corners=False))
    img_batch = torch.cat(imgs, dim=0).to(dev)

    existing = {}
    if args.ckpt and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            prev = json.load(f)
        for row in prev.get("results", []):
            existing[row["label"]] = row

    targets = args.ckpt if args.ckpt else DEFAULT_CKPTS
    results = list(existing.values()) if args.ckpt else []
    for label, path in targets:
        if not os.path.exists(path):
            print(f"[SKIP] missing {label}: {path}")
            continue
        res = audit_checkpoint(label, path, img_batch, dev)
        if args.ckpt:
            results = [r for r in results if r["label"] != label] + [res]
        else:
            results.append(res)
        print(
            f"[{res['label']:20s}] ORL={res['orl_mean']:.4f} | "
            f"PTR_sub={res['ptr_sub_mean']:.4f} [{res['ptr_sub_min']:.3f}, {res['ptr_sub_max']:.3f}] | "
            f"PTR_raw={res['ptr_raw_mean']:.4f} [{res['ptr_raw_min']:.3f}, {res['ptr_raw_max']:.3f}] | "
            f"rms_ratio={res['rms_ratio_out_over_base']:.3f}"
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"dataset": args.dataset, "size": args.size, "n_imgs": img_batch.shape[0], "results": results}, f, indent=2)
    print(f"Saved controllability audit -> {args.out}")


if __name__ == "__main__":
    main()
