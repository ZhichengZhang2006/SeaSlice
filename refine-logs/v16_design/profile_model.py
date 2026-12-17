"""Model-only timing with synthetic inputs. Run from repository root with the mmcv environment."""
import sys
from pathlib import Path
from time import perf_counter
from statistics import median
import gc
import json

import torch
from thop import profile

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from seaslice import SeaSliceSpectralClosedLoopOrtho, SeaSliceTurboSpectralOrtho
from seaslice_v16 import SeaSliceV16


def profile_size(net):
    macs, _, layers = profile(net.eval(), inputs=(torch.rand(1, 3, 256, 256),),
                              ret_layer_info=True, verbose=False)
    # v14 and v15 call F.conv2d directly for the output projection.
    if not layers['outro'][0]:
        macs += 256 * 256 * net.outro.weight.numel()
    return {'params': sum(p.numel() for p in net.parameters()), 'gflops_est': 2e-9 * macs}


@torch.inference_mode()
def measure(nets, h, w, amp, warmup, iters, inputs=None):
    if inputs is None:
        inputs = [torch.rand(1, 3, h, w, device='cuda')]
    results = {name: {'ms': []} for name in nets}
    order = list(nets)
    for idx in range(len(order)):
        x = inputs[idx % len(inputs)]
        for name in order[idx:] + order[:idx]:
            model = nets[name]
            for _ in range(warmup):
                with torch.autocast('cuda', enabled=amp, dtype=torch.float16):
                    model(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            for _ in range(iters):
                with torch.autocast('cuda', enabled=amp, dtype=torch.float16):
                    model(x)
            torch.cuda.synchronize()
            ms = (perf_counter() - start) * 1000 / iters
            row = results[name]
            row['ms'].append(round(ms, 3))
            row['peak_mib'] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            if len(inputs) > 1:
                with torch.autocast('cuda', enabled=amp, dtype=torch.float16):
                    prediction, _ = model(x)
                if prediction.shape != x.shape or not torch.isfinite(prediction).all():
                    raise ValueError(f"Invalid output from {name} at {h} x {w}")
                del prediction, _
        print(h, 'round', idx+1, {k:r['ms'][-1] for k,r in results.items()}, flush=True)
    for row in results.values():
        row['median_ms'] = round(median(row['ms']), 3)
    return {'warmup': warmup, 'iters': iters, 'results': results}


def main():
    torch.manual_seed(20261215)
    torch.set_num_threads(3)
    makers = {'v14': SeaSliceSpectralClosedLoopOrtho, 'v15': SeaSliceTurboSpectralOrtho,
              'v16-P': lambda: SeaSliceV16('P'), 'v16-E': lambda: SeaSliceV16('E')}
    report = {'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
              'size': {k:profile_size(make()) for k,make in makers.items()}}
    print(report, flush=True)
    gc.collect()
    nets = {k:make().cuda().eval() for k,make in makers.items()}
    report['256_fp32'] = measure(nets, 256, 256, False, 10, 32)
    report['1080p_amp_fp16'] = measure(nets, 1080, 1920, True, 3, 6)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
