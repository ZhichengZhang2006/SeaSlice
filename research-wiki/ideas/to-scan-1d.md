---
type: idea
node_id: idea:to-scan-1d
title: "Transmittance-Ordered 1D State-Space Scan (TO-Scan)"
stage: archived
outcome: negative
added: 2026-12-06T08:49:16Z
based_on: []
target_gaps: ["gap:G2"]
tags: ["negative-result", "state-space", "1d-scan", "ablation"]
---

# Transmittance-Ordered 1D State-Space Scan (TO-Scan)

**stage:** `archived`  ·  **outcome:** `negative`

Reorder 2D feature tokens by predicted transmittance T and apply 1D associative state-space scan.

## Thesis
Scanning pixels along physical transmittance order could propagate attenuation context globally.

## Key risks
1D re-indexing destroys 2D spatial neighborhood smoothness in distance field z; beaten by pure 2D conv (22.85-23.01 vs 23.21 dB) with fewer params.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

