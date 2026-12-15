---
type: idea
node_id: idea:implicit-spectral-hyper
title: "v7: Continuous-Frequency Implicit Neural Wiener + Dynamic Water HyperConv"
stage: active
outcome: pending
added: 2026-12-06T08:49:17Z
based_on: []
target_gaps: ["gap:G1", "gap:G2", "gap:G4"]
tags: ["v7", "exploratory", "wiener", "dynamic-conv"]
---

# v7: Continuous-Frequency Implicit Neural Wiener + Dynamic Water HyperConv

**stage:** `active`  ·  **outcome:** `pending`

259.10K exploratory model using a rank-6 coordinate-MLP Fourier filter conditioned on water state plus K=4 dynamic 5x5 depthwise kernel bases.

## Thesis
Making Fourier filtering explicitly frequency-varying and water-conditioned achieves true global spatial deconvolution.

## Key risks
Higher optimization difficulty on small datasets and lower capacity (259K) caused v7 to trail v6/v8 on both UIEB and UFO-120.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

