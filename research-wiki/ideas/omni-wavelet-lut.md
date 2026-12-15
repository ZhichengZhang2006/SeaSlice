---
type: idea
node_id: idea:omni-wavelet-lut
title: "v9: Synthesis of Spatial 3D LUT + 3-Level Haar Wavelet + StripAttn + H/8 MDTA"
stage: piloted
outcome: positive
added: 2026-12-07T06:23:30Z
based_on: []
target_gaps: ["gap:G1", "gap:G3"]
tags: ["v9", "synthesis", "wavelet", "3dlut", "noref-best"]
---

# v9: Synthesis of Spatial 3D LUT + 3-Level Haar Wavelet + StripAttn + H/8 MDTA

**stage:** `piloted`  ·  **outcome:** `positive`

294.41K model (only 2.031G MACs, 46% fewer than v4b) unifying Spatial3DLUT (6x11^3), Opponent color I/O, 3-level Haar DWT/IDWT (H/2, H/4, H/8), StripAttn, and CrossCovMDTA.

## Thesis
Combining nonlinear 3D color LUT mapping with lossless Haar wavelet + axial strip attention achieves top real-world perceptual naturalness with low compute.

## Key risks
Lean c0=20 full-res path yielded 23.799 dB on UIEB (below v4b best_ssim 24.53 / v10 24.62), though setting all-time NIQE records on U45/CH60/EUVP_unpaired.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

