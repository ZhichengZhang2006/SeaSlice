"""CPU design checks before scheduling a GPU pilot."""
from pathlib import Path
import json
import torch
from thop import profile
from common import build_model


def check(name):
    torch.manual_seed(42)
    net = build_model(name)
    params = sum(p.numel() for p in net.parameters())
    macs, _ = profile(net.eval(), inputs=(torch.rand(1, 3, 256, 256),), verbose=False)
    result = dict(params=params, gflops_est=2e-9 * macs)
    if name.startswith("v18"):
        net = build_model(name)
        x = torch.rand(2, 3, 65, 97)
        y, aux = net(x)
        assert x.shape == y.shape and torch.isfinite(y).all()
        y.square().mean().backward()
        # v16 starts with zero output and feedback projections. Test connectivity
        # after the first optimizer update has opened those paths.
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3)
        opt.step()
        opt.zero_grad(set_to_none=True)
        y, aux = net(x)
        y.square().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        for p in (net.hint.weight, net.strength, net.reliability.raw):
            assert p.grad is not None and p.grad.abs().max() > 0
        r = net.reliability
        g, b = torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8)
        assert torch.all(r(g + 0.1, b) < r(g, b))
        assert torch.all(r(g, b + 0.1) < r(g, b))
        result.update(finite=True, monotone=True, odd_shape=list(y.shape))
        budget = (300000, 5) if name.endswith("p") else (200000, 2.5)
        assert params <= budget[0] and 2e-9 * macs <= budget[1]
    print(name, result, flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    results = {name: check(name) for name in ("v16_p", "v16_e", "v18_p", "v18_e")}
    Path("outputs/v18_suite").mkdir(exist_ok=True, parents=True)
    Path("outputs/v18_suite/preflight_cpu.json").write_text(json.dumps(results, indent=2))
