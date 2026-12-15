"""
Speed, Parameters, MACs@256x256, Peak VRAM, and GPU Latency/FPS benchmark (fp32 & fp16).
Adaptive iteration count prevents sluggish WDDM shared-memory paging on heavy full-res baselines.
"""
import argparse
import gc
import json
import os
import sys
import time

import torch
from thop import profile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.common import build_model


def measure_model(name: str, model_name: str, c: int = 32, n_steps: int = 1):
    dev = "cuda"
    net = build_model(model_name, c=c, n_steps=n_steps).to(dev).eval()
    params = sum(p.numel() for p in net.parameters())

    net_cpu = build_model(model_name, c=c, n_steps=n_steps).eval()
    macs, _ = profile(net_cpu, inputs=(torch.rand(1, 3, 256, 256),), verbose=False)

    res = {"name": name, "params": params, "macs_256_G": round(macs / 1e9, 4), "resolutions": {}}
    shapes = [(256, 256), (720, 1280), (1080, 1920), (2160, 3840)]
    for dtype_name, use_amp in [("fp16", True), ("fp32", False)]:
        res["resolutions"][dtype_name] = {}
        for hw in shapes:
            tag = f"{hw[1]}x{hw[0]}"
            try:
                x = torch.rand(1, 3, *hw, device=dev)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                with torch.inference_mode():
                    t_probe = time.perf_counter()
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                        net(x)
                    torch.cuda.synchronize()
                    probe_ms = (time.perf_counter() - t_probe) * 1000.0
                    for _ in range(2):
                        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                            net(x)
                    torch.cuda.synchronize()
                    n = 3 if probe_ms > 200 else (15 if hw[0] > 1080 else 30)
                    t0 = time.perf_counter()
                    for _ in range(n):
                        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                            net(x)
                    torch.cuda.synchronize()
                    ms = (time.perf_counter() - t0) / n * 1000.0
                    vram_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
                res["resolutions"][dtype_name][tag] = {
                    "ms": round(ms, 2),
                    "fps": round(1000.0 / ms, 1),
                    "vram_mb": round(vram_mb, 1),
                }
            except RuntimeError as e:
                res["resolutions"][dtype_name][tag] = {"error": str(e)[:100]}
            finally:
                if "x" in locals():
                    del x
                gc.collect()
                torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="Run only matching spec names and upsert into outputs/speed_benchmark.json")
    args = ap.parse_args()

    os.makedirs("outputs", exist_ok=True)
    # Prevent Windows WDDM from silently paging >8GB allocations to slow system RAM
    torch.cuda.set_per_process_memory_fraction(0.92, 0)
    specs = [
        ("SeaSlice-Tiny", "seaslice", 32, 1),
        ("SeaSlice-Base", "seaslice", 48, 1),
        ("SeaSlice-Pro", "seaslice_pro", 32, 1),
        ("SeaSlice-Pro-v5", "seaslice_pro", 32, 2),
        ("v6-Wavelet-HVI", "v6_wavelet_hvi", 32, 1),
        ("v7-Implicit-Spec", "v7_implicit_spectral_hyper", 32, 1),
        ("v8-NeuralLUT-Strip", "v8_neural_lut_strip", 32, 1),
        ("v9-Omni-WaveletLUT", "v9_omni_wavelet_lut", 32, 1),
        ("v10-Recurrent-Unshuffle", "v10_recurrent_unshuffle", 32, 3),
        ("v11-OrthoPhys", "v11_orthophys", 32, 3),
        ("v12-ClosedLoopOrtho", "v12_closedloop_ortho", 32, 3),
        ("v13-FastClosedLoopOrtho", "v13_fast_closedloop_ortho", 32, 1),
        ("v14-SpectralClosedLoopOrtho", "v14_spectral_closedloop_ortho", 32, 1),
        ("v15-TurboSpectralOrtho", "v15_turbo_spectral_ortho", 32, 1),
        ("TinyUNet", "tiny_unet", 16, 1),
        ("ShallowUWnet", "shallow_uwnet", 64, 1),
    ]
    out_path = "outputs/speed_benchmark.json"
    if args.only:
        only_set = set(args.only)
        specs = [s for s in specs if s[0] in only_set]
        if not specs:
            raise ValueError(f"No specs matched --only={args.only}")
        results = json.load(open(out_path, "r", encoding="utf-8")) if os.path.exists(out_path) else []
    else:
        results = []

    for name, mname, c, ns in specs:
        r = measure_model(name, mname, c, ns)
        if args.only:
            idx = next((i for i, old in enumerate(results) if old["name"] == name), None)
            if idx is None:
                results.append(r)
            else:
                results[idx] = r
        else:
            results.append(r)
        r_fp16 = r["resolutions"]["fp16"]
        r_fp32 = r["resolutions"]["fp32"]
        f1080 = r_fp16.get("1920x1080", {})
        f4k_32 = r_fp32.get("3840x2160", {})
        f4k_16 = r_fp16.get("3840x2160", {})
        print(
            f"{name:14s} | params={r['params']/1e3:6.2f}K | MACs@256={r['macs_256_G']:.3f}G | "
            f"1080p fp16={f1080.get('ms', 'OOM')}ms ({f1080.get('fps', '-')}fps) | "
            f"4K fp32={f4k_32.get('ms', 'OOM')}ms ({f4k_32.get('fps', '-')}fps) | "
            f"4K fp16={f4k_16.get('ms', 'OOM')}ms ({f4k_16.get('fps', '-')}fps) | "
            f"4K VRAM={f4k_16.get('vram_mb', '-')}MB",
            flush=True,
        )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
