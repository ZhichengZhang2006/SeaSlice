# Research Wiki Query Pack

_Auto-generated. Do not edit._

## Open Gaps
# Gap Map

_Field gaps with stable IDs for SeaSlice lightweight Underwater Image Enhancement (UIE)._

## G1: Heavy SOTA Footprint vs Strict `<= 300K` Edge Budget
- Recent SOTA UIE networks rely on 450K–1.87M+ parameters and 6.25–107G FLOPs (`MambaCue` 1,866.19K / 18.33G FLOPs / 58.9 ms; `WWE-UIE` 734.05K / 6.25G FLOPs; `CCL-Net` 451.51K / 107.17G FLOPs), exceeding strict `<= 300K` lightweight edge constraints.

## G2: Over-Parameterized Pixel Restoration Ignoring Low-Frequency & Rank-1 Physics
- Conventional black-box spatial U-Nets treat all channels and spatial frequencies identically, ignoring the empirical facts that 1/16 low-frequency restoration removes 75.4%–93.6% of MSE and `log T` exhibits 99.02%–99.05% rank-1 SVD energy. Conversely, naive `TO-Scan` 1D serialization breaks 2D spatial smoothness, and `v4`'s frequency-invariant `1x1` FFT conv degenerates linearly to local `1x1` mixing.

## G3: Weak Cross-Domain Zero-Shot & No-Reference (`U45`, `CH60`, `EUVP_unpaired`) Generalization
- Models trained on a single paired dataset suffer color/contrast shifts across unseen water types (`U45`, `CH60`, `EUVP_unpaired`) and cross-benchmark transfers (`UIEB -> LSUI / EUVP-s`, `LSUI -
## Failed Ideas (avoid repeating)
- **MixUp Augmentation & Aggressive 50% RandomCrop(256) on 512px**: 
- **3-Scale Gain-FiLM Spectral-Spatial U-Refiner (v4a/v4b/v5)**: 
- **Transmittance-Ordered 1D State-Space Scan (TO-Scan)**: 
## Recent Relationships (79 total)
  exp:exp-v6-wavelet-hvi --supports--> claim:c8-v6-v8-surpass-v4b
  exp:exp-v8-neural-lut-strip --supports--> claim:c8-v6-v8-surpass-v4b
  exp:exp-v7-implicit-spectral --invalidates--> claim:c8-v6-v8-surpass-v4b
  exp:exp-v7-implicit-spectral --invalidates--> idea:implicit-spectral-hyper
  exp:exp-speed-4k-1080p --invalidates--> claim:c9-pro-realtime-4k
  exp:exp-v4a-v4b-5datasets --invalidates--> claim:c10-v4-spectral-freq-selective
  exp:exp-v5-unrolled-ufo --supports--> claim:c11-v5-unrolled-multidataset
  exp:exp-v4a-v4b-5datasets --invalidates--> claim:c12-beat-mambacue-80pct
  idea:omni-wavelet-lut --addresses_gap--> gap:G1
  idea:omni-wavelet-lut --addresses_gap--> gap:G3
  idea:recurrent-unshuffle --addresses_gap--> gap:G1
  idea:recurrent-unshuffle --addresses_gap--> gap:G4
  idea:recurrent-unshuffle --addresses_gap--> gap:G5
  idea:omni-wavelet-lut --tested_by--> exp:exp-v9-omn
