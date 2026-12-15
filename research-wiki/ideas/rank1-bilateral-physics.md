---
type: idea
node_id: idea:rank1-bilateral-physics
title: "Rank-1 Physics-Factorized Bilateral Grid + 9-Scalar Subspace"
stage: piloted
outcome: positive
added: 2026-12-06T08:49:16Z
based_on: []
target_gaps: ["gap:G1", "gap:G2", "gap:G5"]
tags: ["physics", "bilateral-grid", "rank1", "realtime-4k", "tta"]
---

# Rank-1 Physics-Factorized Bilateral Grid + 9-Scalar Subspace

**stage:** `piloted`  ·  **outcome:** `positive`

Compress spatially-varying underwater degradation into a 1-ch range z bilateral grid + sparse delta + 9 global optical scalars (beta_D, beta_B, B_inf).

## Thesis
Low-frequency degradation dominates UIE (75.4-93.6% MSE) and log T is ~99% rank-1; factorizing the bilateral grid + fp32 closed-form inversion achieves high accuracy at 21K params and 4K 30fps, enabling 9-scalar zero-shot TTA.

## Key risks
Single-stage bilateral grid alone lacks high-frequency detail recovery needed to match 1.87M SOTA on dense textures (UIEB/LSUI/UFO).

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

