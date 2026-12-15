---
type: idea
node_id: idea:recurrent-unshuffle
title: "v10: Lossless PixelUnshuffle(2) + 2-Level Haar + T=3 Recurrent State Refinement"
stage: active
outcome: positive
added: 2026-12-07T06:23:30Z
based_on: []
target_gaps: ["gap:G1", "gap:G4", "gap:G5"]
tags: ["v10", "recurrent", "pixelunshuffle", "4k-capable", "uieb-sota"]
---

# v10: Lossless PixelUnshuffle(2) + 2-Level Haar + T=3 Recurrent State Refinement

**stage:** `active`  ·  **outcome:** `positive`

290.27K model shifting 100% of Stage-2 convs into H/2->H/4->H/8 via PixelUnshuffle(2) for wider [44,56,72] channels and T=3 weight-shared recurrent iterations with hidden state h1.

## Thesis
Eliminating heavy full-res 256x256 convs enables 4K inference without OOM on 8GB VRAM while trading recurrent steps for ~850K effective capacity on paired PSNR/MSE.

## Key risks
Direct PixelShuffle(2) output without a final full-res smoothing conv raises raw NIQE vs v9 (U45 4.365 vs 3.976); remaining 4 paired datasets actively running.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

