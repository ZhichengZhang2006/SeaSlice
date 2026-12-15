# Gap Map

_Field gaps with stable IDs for SeaSlice lightweight Underwater Image Enhancement (UIE)._

## G1: Heavy SOTA Footprint vs Strict `<= 300K` Edge Budget
- Recent SOTA UIE networks rely on 450K–1.87M+ parameters and 6.25–107G FLOPs (`MambaCue` 1,866.19K / 18.33G FLOPs / 58.9 ms; `WWE-UIE` 734.05K / 6.25G FLOPs; `CCL-Net` 451.51K / 107.17G FLOPs), exceeding strict `<= 300K` lightweight edge constraints.

## G2: Over-Parameterized Pixel Restoration Ignoring Low-Frequency & Rank-1 Physics
- Conventional black-box spatial U-Nets treat all channels and spatial frequencies identically, ignoring the empirical facts that 1/16 low-frequency restoration removes 75.4%–93.6% of MSE and `log T` exhibits 99.02%–99.05% rank-1 SVD energy. Conversely, naive `TO-Scan` 1D serialization breaks 2D spatial smoothness, and `v4`'s frequency-invariant `1x1` FFT conv degenerates linearly to local `1x1` mixing.

## G3: Weak Cross-Domain Zero-Shot & No-Reference (`U45`, `CH60`, `EUVP_unpaired`) Generalization
- Models trained on a single paired dataset suffer color/contrast shifts across unseen water types (`U45`, `CH60`, `EUVP_unpaired`) and cross-benchmark transfers (`UIEB -> LSUI / EUVP-s`, `LSUI -> EUVP-s / EUVP-d`). Additionally, two-stage coupled refiners dilute single-stage 9-scalar TTA controllability.

## G4: `<= 300K` Capacity Ceiling on `LSUI` and 2× SR `UFO-120`
- Within `<= 300K` (`v4b` 295.75K), SeaSlice-Pro trails `MambaCue` (1.866M) on large diverse-water `LSUI` (`30.50 / 0.9295` vs `31.41 / 0.9359`) and 2× SR `UFO-120` PSNR (`27.87` vs `28.61`), as well as `UIEB` SSIM/MSE (`0.9195 / 425.6` vs `0.9245 / 366.4`). Closing this gap requires higher-leverage inductive biases (e.g., Wavelet-Opponent decoupling, spatial-varying 3D LUTs, strip attention) rather than brute-force depth/width.

## G5: High-Resolution (1080p / 4K) Real-Time Throughput Gap in Two-Stage Refiners
- Single-stage `SeaSlice-Tiny` (21.38K) achieves **129.4 fps @1080p** and **30.4 fps @4K (fp16)**, whereas full-resolution Stage-2 U-Refiners (`v4b` 295.75K, `v5` 297.96K) drop to **2.5 fps / 1.2 fps @1080p** and trigger **CUDA OOM at 4K** on 8 GB GPUs.
