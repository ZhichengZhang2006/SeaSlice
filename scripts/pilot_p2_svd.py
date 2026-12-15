"""
Pilot Experiment P2: Inspect SVD rank-1 energy ratio of unconstrained log_T learned by A2 (full_t).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.common import build_model
from seaslice.data import PAIRED_SPLITS, PairedDataset
from seaslice.metrics import log_t_svd_energy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--datasets", nargs="+", default=["uieb", "lsui"])
    ap.add_argument("--out", default="outputs/pilot_p2_svd.json")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=dev, weights_only=False)
    margs = ckpt["args"]
    net = build_model(
        margs["model"],
        c=margs.get("c", 32),
        grid_size=margs.get("grid_size", 16),
        grid_depth=margs.get("grid_depth", 8),
        scan_mode=margs.get("scan_mode", "mip_desc"),
        use_residual=not margs.get("no_residual", False),
        use_gain_gate=not margs.get("no_gain_gate", False),
    ).to(dev)
    net.load_state_dict(ckpt["ema"] if "ema" in ckpt else ckpt["model"])
    net.eval()

    results = {}
    with torch.inference_mode():
        for ds in args.datasets:
            inp_d, gt_d = PAIRED_SPLITS[ds]["test"]
            loader = DataLoader(PairedDataset(inp_d, gt_d, train=False, cache_in_ram=False), batch_size=1, shuffle=False)
            l1_all, l2_all = [], []
            for inp, _, _ in loader:
                inp = inp.to(dev)
                _, aux = net(inp)
                r1, r2 = log_t_svd_energy(aux["log_t"])
                l1_all.extend(r1)
                l2_all.extend(r2)
            results[ds] = {
                "n_images": len(l1_all),
                "sigma1_over_sum_mean": round(float(np.mean(l1_all)), 4),
                "sigma1_over_sum_std": round(float(np.std(l1_all)), 4),
                "energy_rank1_sq_mean": round(float(np.mean(l2_all)), 4),
                "energy_rank1_sq_std": round(float(np.std(l2_all)), 4),
            }
            print(
                f"[Pilot P2 {ds.upper()}] sigma1/sum={results[ds]['sigma1_over_sum_mean']*100:.2f}% | "
                f"sigma1^2/sum^2={results[ds]['energy_rank1_sq_mean']*100:.2f}%"
            )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
