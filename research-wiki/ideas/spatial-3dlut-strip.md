---
type: idea
node_id: idea:spatial-3dlut-strip
title: "v8: Spatial-Varying 3D Color LUT + Anisotropic Underwater Strip-Attention"
stage: active
outcome: pending
added: 2026-12-06T08:49:17Z
based_on: []
target_gaps: ["gap:G1", "gap:G3", "gap:G4"]
tags: ["v8", "exploratory", "3dlut", "strip-attention"]
---

# v8: Spatial-Varying 3D Color LUT + Anisotropic Underwater Strip-Attention

**stage:** `active`  ·  **outcome:** `pending`

285.08K exploratory model combining M=8 basis 13^3 3D Color LUTs (blended globally by water state and spatially by range z) with 1x13/13x1 + HV axial strip-pooling attention.

## Thesis
Explicit 3D color manifold warping handles nonlinear water/ISP casts efficiently while axial strip attention models vertical depth gradients and horizontal caustics.

## Key risks
3D LUT + strip attention UFO/LSUI multi-dataset convergence still pending Wave 2-3 completion.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

