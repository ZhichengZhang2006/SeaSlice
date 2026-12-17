"""Local single-channel perturbations on the fixed DUO validation list."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from freeze_nr_validation import DEST, DUO
from scripts.eval import load_checkpoint
from seaslice.data import _read_rgb_np, _resize_to_square


def variants(x, index):
    # Same noise field at both amplitudes. No image content based selection.
    noise = torch.randn((128, 128), generator=torch.Generator().manual_seed(42000 + index))
    batch = x.repeat(13, 1, 1, 1)
    for j, level in enumerate((0.25, 0.5, 0.025, 0.05)):
        for channel in range(3):
            region = batch[1 + 3*j + channel, channel, 64:192, 64:192]
            if j < 2:
                region.mul_(1 - level)
            else:
                region.add_(noise * level).clamp_(0, 1)
    return batch


def responses(r):
    if r.shape != (13, 3, 32, 32) or not torch.isfinite(r).all():
        raise ValueError(f"Invalid response {r.shape}")
    # Positive means confidence decreased. Exclude a two-cell transition band.
    delta = (r[:1] - r[1:]).reshape(4, 3, 3, 32, 32)
    mask = torch.ones((32, 32), dtype=torch.bool)
    mask[6:26, 6:26] = False
    inside = delta[..., 10:22, 10:22].mean((-1, -2))
    local = inside.diagonal(dim1=1, dim2=2)
    outside = delta[..., mask].mean(-1).diagonal(dim1=1, dim2=2)
    other = (inside.sum(2) - local) / 2
    return torch.stack((local, local - other, local - outside), dim=-1).numpy()


def summary(values):
    out = {}
    rng = np.random.default_rng(42)
    ids = rng.integers(len(values), size=(10000, len(values)))
    for j, label in enumerate(("attenuation25", "attenuation50", "noise025", "noise05")):
        v = values[:, j]
        means = v.mean(axis=1)
        ci = np.quantile(means[ids].mean(axis=1), [0.025, 0.975], axis=0)
        out[label] = dict(rgb=v.mean(0).tolist(), mean=means.mean(0).tolist(),
                          ci95=ci.tolist(), positive_fraction=(means > 0).mean(0).tolist())
    return out


@torch.inference_mode()
def probe(ckpt, images):
    net, cfg = load_checkpoint(str(ckpt), "cpu")
    if (ckpt.name != "best_audit.pt" or cfg["dataset"] != "uieb" or cfg["seed"] != 42
            or cfg["model"] not in ("v16_p", "v16_e", "v18_p", "v18_e")):
        raise ValueError(ckpt)
    results = {"transmission_proxy": []}
    if hasattr(net, "reliability"):
        results["learned_reliability"] = []
    for i, row in enumerate(images):
        path = DUO / row["file"]
        a = _resize_to_square(_read_rgb_np(str(path)), 256)
        if sha256(a.tobytes()).hexdigest() != row["rgb256"]:
            raise ValueError(path)
        x = torch.from_numpy(a.copy()).permute(2, 0, 1)[None].float() / 255
        batch = variants(x, i)
        grid, p, water, guide = net.physics.encode(batch)
        gain, back = net._preview(grid, p, guide)
        results["transmission_proxy"].append(responses(torch.exp(-gain)))
        if "learned_reliability" in results:
            results["learned_reliability"].append(responses(net.guidance(batch, gain, back)[1]))
        if (i + 1) % 30 == 0:
            print(cfg["model"], i + 1, flush=True)
    data = dict(model=cfg["model"], checkpoint=sha256(ckpt.read_bytes()).hexdigest(),
                files=[r["file"] for r in images], columns=["local_drop", "channel_specificity", "spatial_specificity"],
                summary={k: summary(np.stack(v)) for k, v in results.items()},
                per_image={k: np.stack(v).tolist() for k, v in results.items()})
    dest = Path("outputs/reliability_v1")
    dest.mkdir(exist_ok=True, parents=True)
    output = dest / (cfg["model"] + ".json")
    with output.open("x", encoding="utf8") as f:
        json.dump(data, f, allow_nan=False)
    for key, block in data["summary"].items():
        print(key, {k: np.round(v["mean"], 6).tolist() for k, v in block.items()}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", type=Path, nargs="+")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    lock = DEST.read_text(encoding="utf8")
    if sha256(lock.encode()).hexdigest() != "1a71f4897771c910c0a9bf516ffe388540e22f19294b35914edf74d2ff40e7cc":
        raise ValueError("Changed DUO lock")
    for ck in args.checkpoints:
        probe(ck, json.loads(lock)["images"])
