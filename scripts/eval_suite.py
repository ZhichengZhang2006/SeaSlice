"""
Batch evaluator across checkpoints, paired/unpaired datasets, and optional 9-scalar TTA.
Saves consolidated JSON tables to --out.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.eval import eval_paired_set, eval_unpaired_set, load_checkpoint
from seaslice.metrics import LPIPSMetric


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="List of label=ckpt_path pairs (or dir paths)")
    ap.add_argument("--paired", nargs="*", default=["uieb", "lsui", "ufo", "euvp_s", "euvp_d"])
    ap.add_argument("--unpaired", nargs="*", default=["u45", "ch60"])
    ap.add_argument("--tta_runs", nargs="*", default=[], help="Labels on which to ALSO run --tta")
    ap.add_argument("--tta_steps", type=int, default=3)
    ap.add_argument("--eval_size", type=int, default=0)
    ap.add_argument("--lpips", action="store_true")
    ap.add_argument("--niqe", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lpips_fn = LPIPSMetric(dev) if args.lpips else None
    from seaslice.metrics import NIQEMetric
    niqe_fn = NIQEMetric(dev) if args.niqe else None
    results = {}

    for item in args.runs:
        if "=" in item:
            label, path = item.split("=", 1)
        else:
            label, path = os.path.basename(item.rstrip("\\/")), os.path.join(item, "best.pt")
        if not os.path.exists(path):
            print(f"[SKIP] {label}: missing {path}", flush=True)
            continue
        net, margs = load_checkpoint(path, dev)
        n_params = sum(p.numel() for p in net.parameters())
        entry = {"ckpt": path, "params": n_params, "model_args": margs, "eval_size": args.eval_size, "paired": {}, "unpaired": {}}
        print(f"\n=== Evaluating {label} ({n_params/1e3:.2f}K, eval_size={args.eval_size}) ===", flush=True)
        for ds in args.paired:
            r = eval_paired_set(net, ds, dev, tta=False, lpips_fn=lpips_fn, eval_size=args.eval_size)
            entry["paired"][ds] = r
            print(f"  [{ds:7s}] PSNR={r['psnr']:6.3f} SSIM={r['ssim']:.4f} MSE={r['mse']:6.2f} UIQM={r['uiqm']:.3f} UCIQE={r['uciqe']:.4f}"
                  + (f" LPIPS={r['lpips']:.4f}" if "lpips" in r else ""), flush=True)
        for ds in args.unpaired:
            r = eval_unpaired_set(net, ds, dev, tta=False, niqe_fn=niqe_fn)
            entry["unpaired"][ds] = r
            print(f"  [{ds:7s}] UIQM={r['uiqm']:.3f} UCIQE={r['uciqe']:.4f} Ent={r['entropy']:.3f}"
                  + (f" NIQE={r['niqe']:.3f}" if "niqe" in r else ""), flush=True)
        results[label] = entry

        if label in args.tta_runs:
            tta_label = f"{label}+TTA"
            t_entry = {"ckpt": path, "params": n_params, "model_args": margs, "tta": True, "eval_size": args.eval_size, "paired": {}, "unpaired": {}}
            print(f"\n=== Evaluating {tta_label} (steps={args.tta_steps}) ===", flush=True)
            for ds in args.paired:
                r = eval_paired_set(net, ds, dev, tta=True, tta_steps=args.tta_steps, lpips_fn=lpips_fn, eval_size=args.eval_size)
                t_entry["paired"][ds] = r
                print(f"  [{ds:7s}] PSNR={r['psnr']:6.3f} SSIM={r['ssim']:.4f} MSE={r['mse']:6.2f} UIQM={r['uiqm']:.3f} UCIQE={r['uciqe']:.4f} ({r.get('tta_ms_per_img', 0):.1f}ms)", flush=True)
            for ds in args.unpaired:
                r = eval_unpaired_set(net, ds, dev, tta=True, tta_steps=args.tta_steps, niqe_fn=niqe_fn)
                t_entry["unpaired"][ds] = r
                print(f"  [{ds:7s}] UIQM={r['uiqm']:.3f} UCIQE={r['uciqe']:.4f} Ent={r['entropy']:.3f} ({r.get('tta_ms_per_img', 0):.1f}ms)", flush=True)
            results[tta_label] = t_entry

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
