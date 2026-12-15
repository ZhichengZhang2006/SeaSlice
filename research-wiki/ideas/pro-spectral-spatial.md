---
type: idea
node_id: idea:pro-spectral-spatial
title: "3-Scale Gain-FiLM Spectral-Spatial U-Refiner (v4a/v4b/v5)"
stage: piloted
outcome: mixed
added: 2026-12-06T08:49:17Z
based_on: []
target_gaps: ["gap:G1", "gap:G3", "gap:G4", "gap:G5"]
tags: ["seaslice-pro", "v4b", "v5", "spectral", "unrolled"]
---

# 3-Scale Gain-FiLM Spectral-Spatial U-Refiner (v4a/v4b/v5)

**stage:** `piloted`  ·  **outcome:** `mixed`

295.75K-297.96K Stage-2 U-Refiner with Gain-FiLM NAFBlocks, rfft2 SpectralBlocks (v4), and optional n_steps=2 weight-shared unrolling (v5).

## Thesis
Pairing Stage-1 deep supervision with a <=300K 3-scale spectral-spatial refiner closes much of the gap to 1.87M SOTA.

## Key risks
Frequency-invariant 1x1 FFT conv collapses linearly to 1x1 spatial mixing; full-res Stage-2 drops 1080p to 1.2-2.5 fps and OOMs at 4K; v4b still trails MambaCue on LSUI (-0.91 dB) and UFO PSNR (-0.75 dB).

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

