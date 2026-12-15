"""
Pilot Experiment P1: How much of underwater degradation lives in low frequencies?
Evaluates low-frequency swap across UIEB-test, LSUI-test, EUVP-d-test, UFO-test.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from seaslice.data import PAIRED_SPLITS, _match_pairs


def low_pass(x: np.ndarray, f: int) -> np.ndarray:
    h, w = x.shape[:2]
    small = cv2.resize(x, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def psnr_mse(a: np.ndarray, b: np.ndarray):
    mse = float(np.mean((np.clip(a, 0.0, 1.0) - b) ** 2))
    return float(10.0 * np.log10(1.0 / max(mse, 1e-10))), mse


def eval_split(ds_name: str, factors=(8, 16, 32), max_side: int = 512):
    inp_dir, gt_dir = PAIRED_SPLITS[ds_name]["test"]
    pairs = _match_pairs(inp_dir, gt_dir)
    stats = {f: {"raw": [], "swap_low": [], "swap_high": [], "frac": []} for f in factors}
    for inp_p, gt_p, _ in pairs:
        x = cv2.imread(inp_p)[..., ::-1].astype(np.float32) / 255.0
        y = cv2.imread(gt_p)[..., ::-1].astype(np.float32) / 255.0
        if y.shape[:2] != x.shape[:2]:
            y = cv2.resize(y, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_AREA)
        if max_side and max(x.shape[:2]) > max_side:
            s = max_side / max(x.shape[:2])
            dsize = (round(x.shape[1] * s), round(x.shape[0] * s))
            x = cv2.resize(x, dsize, interpolation=cv2.INTER_AREA)
            y = cv2.resize(y, dsize, interpolation=cv2.INTER_AREA)
        p0, m0 = psnr_mse(x, y)
        for f in factors:
            lx, ly = low_pass(x, f), low_pass(y, f)
            pa, ma = psnr_mse(x - lx + ly, y)
            pb, _ = psnr_mse(lx + (y - ly), y)
            st = stats[f]
            st["raw"].append(p0)
            st["swap_low"].append(pa)
            st["swap_high"].append(pb)
            st["frac"].append(1.0 - ma / max(m0, 1e-10))

    out = {"dataset": ds_name, "n_images": len(pairs), "factors": {}}
    for f in factors:
        st = stats[f]
        out["factors"][str(f)] = {
            "psnr_raw": round(float(np.mean(st["raw"])), 2),
            "psnr_swap_low": round(float(np.mean(st["swap_low"])), 2),
            "psnr_swap_high": round(float(np.mean(st["swap_high"])), 2),
            "mse_removed_pct": round(100.0 * float(np.mean(st["frac"])), 1),
        }
    return out


def main():
    os.makedirs("outputs", exist_ok=True)
    all_res = []
    for ds in ("uieb", "lsui", "euvp_d", "ufo"):
        r = eval_split(ds)
        all_res.append(r)
        print(f"\n=== Pilot P1: {ds.upper()} ({r['n_images']} images) ===")
        for f, d in r["factors"].items():
            print(
                f"  factor={f:>2s} | raw={d['psnr_raw']:5.2f} dB | swap_LOW={d['psnr_swap_low']:5.2f} dB | "
                f"swap_HIGH={d['psnr_swap_high']:5.2f} dB | MSE_removed_by_low={d['mse_removed_pct']:5.1f}%"
            )
    with open("outputs/pilot_p1_lowfreq.json", "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)


if __name__ == "__main__":
    main()
