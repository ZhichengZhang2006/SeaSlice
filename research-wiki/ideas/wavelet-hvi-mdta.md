---
type: idea
node_id: idea:wavelet-hvi-mdta
title: "v6: Lossless 2D Haar Wavelet + Opponent Color-Luminance + H/4 MDTA"
stage: active
outcome: pending
added: 2026-12-06T08:49:17Z
based_on: []
target_gaps: ["gap:G1", "gap:G3", "gap:G4"]
tags: ["v6", "exploratory", "wavelet", "opponent-color", "mdta"]
---

# v6: Lossless 2D Haar Wavelet + Opponent Color-Luminance + H/4 MDTA

**stage:** `active`  ·  **outcome:** `pending`

290.92K exploratory model replacing strided downsampling and FFT 1x1 with orthonormal 2-level Haar DWT/IDWT, Opponent L/RG/BY decoupling, directional HF blocks, and bf16 H/4 MDTA.

## Thesis
Separating low-frequency illumination/color cast from directional high-frequency edges without aliasing improves cross-domain and no-reference perceptual quality.

## Key risks
80-epoch scratch training with VGG@128 may under-converge vs 200-epoch warm-start v4b on in-domain PSNR.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

