"""Validate local v16 checkpoints and repeat the pre-training timing protocol on UIEB images."""
import os
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from profile_model import measure
from scripts.common import build_model
from scripts.report_v16 import HISTORY, MODELS, EPOCHS, OUT, VERSIONS, complete, load, tasks, write
from seaslice.data import PAIRED_SPLITS, PairedDataset


def restore(model, dataset):
    folder = VERSIONS / model / dataset
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    args = checkpoint["args"]
    done = load(folder / "DONE.json")
    if (args["model"] != model or args["dataset"] != dataset or checkpoint["epoch"] != done["best_epoch"]
            or args["seed"] != 42 or args["epochs"] != EPOCHS[dataset]):
        raise ValueError(f"Checkpoint metadata mismatch in {folder}")
    net = build_model(model)
    net.load_state_dict(checkpoint["ema"], strict=True)
    if sum(t.numel() for t in net.parameters()) != done["params"]:
        raise ValueError(f"Parameter count mismatch in {folder}")
    if not all(torch.isfinite(t).all().item() for t in net.state_dict().values()):
        raise ValueError(f"Non-finite checkpoint in {folder}")
    print(model, dataset, "best epoch", checkpoint["epoch"], "OK", flush=True)
    phys, psnr = checkpoint["val_phys_psnr"], checkpoint["val_psnr"]
    stage = dict(epoch=checkpoint["epoch"], val_phys_psnr=phys, val_psnr=psnr, refine_db=psnr-phys)
    return net.eval(), stage


def main():
    os.chdir(ROOT)
    torch.set_num_threads(3)
    if not all(complete(t) for t in tasks()):
        raise RuntimeError("Complete the v16 queue before measuring latency")
    models = {**HISTORY, **{m:m for m in MODELS}}
    stages, nets = {}, {}
    for key, model in models.items():
        rows = {}
        for dataset in EPOCHS:
            net, rows[dataset] = restore(model, dataset)
            if dataset == "uieb":
                nets[key] = net.cuda()
        avg = {k:round(mean(r[k] for r in rows.values()),5)
               for k in ("val_phys_psnr", "val_psnr", "refine_db")}
        stages[key] = dict(per_dataset=rows, average=avg)
    write(OUT / "validation_stages.json", stages)
    dataset = PairedDataset(*PAIRED_SPLITS["uieb"]["test"], train=False, cache_in_ram=False)
    samples = [dataset[i*len(dataset)//len(nets)] for i in range(len(nets))]
    report = dict(start=datetime.now().isoformat(), gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), images=[sample[2] for sample in samples],
                  weights={k:str(VERSIONS / m / "uieb" / "best.pt") for k,m in models.items()},
                  protocol="EMA. One UIEB input per round. Rotate model order. Batch 1. CUDA sync. No TTA or I/O.")
    for key,h,w,amp,warmup,iters in [("256_fp32",256,256,False,10,32),
                                    ("1080p_amp_fp16",1080,1920,True,3,6)]:
        inputs = [F.interpolate(x.unsqueeze(0), size=(h,w), mode="bilinear",
                                align_corners=False).cuda() for x,_,_ in samples]
        report[key] = measure(nets,h,w,amp,warmup,iters,inputs)
        del inputs
    report["end"] = datetime.now().isoformat()
    write(OUT / "trained_latency.json", report)
    for k in nets:
        print(k, *[report[key]["results"][k]["median_ms"] for key in ("256_fp32","1080p_amp_fp16")])


if __name__ == "__main__":
    main()
