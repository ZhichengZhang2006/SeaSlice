"""Evaluate audited EMA on the de-duplicated validation split only."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from eval import load_checkpoint
from seaslice.data import PairedDataset, PAIRED_SPLITS
from seaslice.metrics import calc_mse_u8, calc_psnr, calc_ssim, tensor_to_uint8

AUDIT = Path("refine-logs/audit_20261215/overlap_256.csv")


@torch.inference_mode()
def evaluate(path):
    if path.name != "best_audit.pt":
        raise ValueError("Require best_audit.pt")
    net, cfg = load_checkpoint(str(path), "cpu")
    ds = cfg["dataset"]
    if not cfg.get("audit_val") or cfg["eval_size"] != 256:
        raise ValueError("Unexpected checkpoint protocol")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    with AUDIT.open(encoding="utf-8-sig") as f:
        excluded = {r["image"] for r in csv.DictReader(f) if r["dataset"] == ds and r["split"] == "val"}
    data = PairedDataset(*PAIRED_SPLITS[ds]["val"], train=False, cache_in_ram=False, eval_size=256)
    data.pairs = [p for p in data.pairs if p[2] not in excluded]
    if len(data) != ck["retained"] or not len(data):
        raise ValueError("Validation count differs from training audit")
    rows = []
    for i in range(len(data)):
        x, gt, name = data[i]
        y = net(x[None])[0][0]
        if not torch.isfinite(y).all():
            raise ValueError(name)
        u, v = tensor_to_uint8(y), tensor_to_uint8(gt)
        rows.append(dict(file=name, psnr=float(calc_psnr(u, v)), ssim=float(calc_ssim(u, v)),
                         mse=float(calc_mse_u8(u, v))))
    means = {k: float(np.mean([r[k] for r in rows])) for k in ("psnr", "ssim", "mse")}
    result = dict(model=cfg["model"], dataset=ds, seed=cfg["seed"], epoch=ck["epoch"],
                  checkpoint=sha256(path.read_bytes()).hexdigest(), mean=means, images=rows)
    print(cfg["model"], ds, len(rows), means, flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--dest", type=Path, default=Path("outputs/paired_validation_v1"))
    args = ap.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    for path in args.paths:
        r = evaluate(path)
        file = args.dest / "{model}_seed{seed}_{dataset}.json".format(**r)
        payload = json.dumps(r, indent=2, allow_nan=False)
        with file.open("x", encoding="utf8") as f:
            f.write(payload)
