"""CPU-only DUO validation. No test loaders, TTA or checkpoint selection."""
import argparse
import json
from pathlib import Path
from hashlib import sha256

import cv2
import numpy as np
import torch
from freeze_nr_validation import DEST, DUO
from scripts.eval import load_checkpoint
from seaslice.data import _read_rgb_np, _resize_to_square
from seaslice.metrics import NIQEMetric, calc_entropy, calc_uiqm, calc_uciqe, tensor_to_uint8

WEIGHTS = Path("outputs/external/URanker_ckpt-450eb36d.pth")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="raw or path to a UIEB best_audit.pt")
    parser.add_argument("--dest", type=Path, default=Path("outputs/duo_validation_v1"))
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    lock = DEST.read_text(encoding="utf8")
    manifest_sha = sha256(lock.replace("\n", "\r\n").encode()).hexdigest()
    if manifest_sha != "43de6f51a9fd068cea6f1fa34a1fe31f763c69a8086a8a602d4b1ebcc6b4478a":
        raise ValueError("DUO validation lock changed")
    records = json.loads(lock)["images"]
    if len(records) != 120 or len({r["sha256"] for r in records}) != 120:
        raise ValueError("Invalid DUO validation manifest")
    inputs = []
    for r in records:
        path = DUO / r["file"]
        a = _resize_to_square(_read_rgb_np(str(path)), 256)
        if digest(path) != r["sha256"] or sha256(a.tobytes()).hexdigest() != r["rgb256"]:
            raise ValueError(path)
        inputs.append(torch.from_numpy(a.copy()).permute(2, 0, 1)[None].float() / 255)
    from pyiqa.archs.uranker_arch import URanker
    niqe = NIQEMetric("cpu")
    if niqe.fn is None:
        raise RuntimeError("NIQE unavailable")
    weight_sha = digest(WEIGHTS)
    if weight_sha != "450eb36d2504478a09588008a9f4b5e7974dc8f9172668623e28f8e86fbfcea4":
        raise ValueError("Unexpected URanker weights")
    rank = URanker(pretrained=False).eval()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    rank.load_state_dict(state.get("params", state), strict=True)
    for run in args.runs:
        net, name, cksha = None, "raw", None
        if run != "raw":
            p = Path(run)
            if p.name != "best_audit.pt":
                raise ValueError("Use the audited validation checkpoint")
            cksha = digest(p)
            net, conf = load_checkpoint(str(p), "cpu")
            if conf["dataset"] != "uieb":
                raise ValueError("UIEB only")
            name = conf["model"] + "_seed" + str(conf["seed"])
        rows = []
        for r, x in zip(records, inputs):
            y = x if net is None else net(x)[0]
            if not torch.isfinite(y).all():
                raise ValueError(r["file"])
            y = y.clamp(0, 1)
            u = tensor_to_uint8(y[0])
            scores = dict(uiqm=float(calc_uiqm(u)), uciqe=float(calc_uciqe(u)),
                          niqe=niqe(y), uranker=rank(y).item(), entropy=float(calc_entropy(u)),
                          high=float((u == 255).mean()), low=float((u == 0).mean()))
            if not np.isfinite(list(scores.values())).all():
                raise ValueError(r["file"])
            rows.append(dict(file=r["file"], **scores))
            if len(rows) % 30 == 0:
                print(name, len(rows), flush=True)
        means = {k: float(np.mean([r[k] for r in rows])) for k in scores}
        result = dict(model=name, checkpoint=cksha, manifest=manifest_sha, uranker_sha=weight_sha,
                      mean=means, images=rows)
        target = args.dest / (name + ".json")
        with target.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        print(name, means, flush=True)


if __name__ == "__main__":
    main()
