# SeaSlice: Physics-Factorized Bilateral & Unrolled Spectral-Spatial UIE (<= 300K Params)

## Current research

[Research goals and evaluation criteria](RESEARCH_GOALS.md) · [Version history and reproduction](VERSIONS.md)

The current reference models are v16-P (281,746 parameters) and v16-E (200,834 parameters). The v17-E decoder pilot did not meet its expansion criteria. See the [five-domain evaluation](outputs/v16_suite/summary.md) and [pilot decision](outputs/v17_suite/decision.md). The Tiny and Pro measurements below refer to earlier architectures.

Lightweight Underwater Image Enhancement grounded in *"Estimate the water, not the image"* (`21.38K` real-time 4K `SeaSlice-Tiny` and `295.75K–297.96K <= 300K` `SeaSlice-Pro`).

## Key Components
- [seaslice/model.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/seaslice/model.py): Stage-1 `SeaSlice-Tiny` (`21.38K`, `0.072G` MACs, 4K fp16 `30.4 fps`, 1080p fp16 `129.4 fps`) with rank-1 range bilateral grid + 9 optical scalars.
- [seaslice/pro_model.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/seaslice/pro_model.py): `SeaSlice-Pro` (`v4`: `295.75K`, `13.57 ms` @256; `v5` `n_steps=2` unrolled: `297.96K`, `18.10 ms` @256) with Physics Confidence Blender, `GainNAFBlock` (`FastLN2d`), and 2D `rfft2/irfft2` `SpectralBlock`.
- [seaslice/losses.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/seaslice/losses.py): Differentiable Sea-thru `backscatter_prior_loss`, Charbonnier/RMSE/SSIM/FFT/VGG19 losses, and frozen-weight 9-scalar `calibrate()` TTA.
- [scripts/train.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/scripts/train.py), [scripts/eval.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/scripts/eval.py), [scripts/unit_tests.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/scripts/unit_tests.py), [scripts/benchmark_speed.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/scripts/benchmark_speed.py).

## Quick Commands
```powershell
# 1. Run unit tests (enforces <=300K parameter cap & TTA weight freeze)
D:\Anaconda\envs\mmcv\python.exe scripts\unit_tests.py

# 2. Measure MACs, VRAM, and inference speed
D:\Anaconda\envs\mmcv\python.exe scripts\benchmark_speed.py

# 3. Train SeaSlice-Pro v4b or v5 (example: UFO-120)
D:\Anaconda\envs\mmcv\python.exe scripts\train.py --model seaslice_pro --n_steps 2 --dataset ufo --c 32 --c_ref 32 --grid_size 32 --grid_depth 12 --epochs 60 --batch_size 4 --grad_accum 2 --lr 6e-4 --eval_size 256 --use_vgg --out_dir outputs\versions\v5_pro_298k_unrolled\ufo

# 4. Evaluate checkpoint & save visual grids
D:\Anaconda\envs\mmcv\python.exe scripts\eval.py --ckpt outputs\versions\v4b_pro_296k_spectral_reg\uieb\best_ssim.pt --paired uieb --unpaired u45 ch60 --eval_size 256 --save_vis 4 --vis_dir outputs\vis_final
```

## Documentation & Results
- Full Chinese Experiment Report: [outputs/EXPERIMENT_REPORT.md](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/EXPERIMENT_REPORT.md)
- Version Registry (`v0`–`v5`): [outputs/VERSIONS.md](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/VERSIONS.md)
- Visual Comparison Grids: `outputs/vis_final/`
