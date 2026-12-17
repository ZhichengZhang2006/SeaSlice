"""CPU smoke tests on synthetic RGB, no dataset access."""
import argparse
import gc
import json
from pathlib import Path
import sys
from collections import Counter
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.pinned_uie import ExternalUIE, SOURCES


def check(key):
    torch.manual_seed(42)
    model = ExternalUIE(key)
    x = torch.rand(1, 3, 256, 256)
    with torch.inference_mode():
        model.eval()
        y, aux = model(x)
        assert torch.isfinite(aux["j_raw"]).all() and y.shape == x.shape
        assert torch.equal(y, aux["j_raw"].clamp(0, 1))
    model.train()
    y, _ = model(x[:, :, :64, :64].contiguous())
    y.square().mean().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    missing = Counter()
    for name, parameter in model.net.named_parameters():
        if parameter.requires_grad and parameter.grad is None:
            missing[name.split(".")[0]] += parameter.numel()
    assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().max() > 0 for g in grads)
    result = dict(model=key, params=sum(p.numel() for p in model.parameters()),
                  connected=sum(g.numel() for g in grads), no_gradient_by_module=dict(missing),
                  frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                  sha256=SOURCES[key][2],
                  inference_size=256, backward_size=64, device="cpu", torch=str(torch.__version__))
    print(result, flush=True)
    Path(f"outputs/external/{key}_check.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*")
    args = ap.parse_args()
    torch.set_num_threads(2)
    failures = []
    for k in args.models or SOURCES:
        try:
            check(k)
        except Exception as exc:
            failures.append((k, repr(exc)))
        gc.collect()
    if failures:
        raise RuntimeError(failures)
