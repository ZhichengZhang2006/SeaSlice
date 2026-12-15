---
type: idea
node_id: idea:mixup-and-bigcrop
title: "MixUp Augmentation & Aggressive 50% RandomCrop(256) on 512px"
stage: archived
outcome: negative
added: 2026-12-06T08:49:16Z
based_on: []
target_gaps: ["gap:G3"]
tags: ["negative-result", "augmentation", "overfitting"]
---

# MixUp Augmentation & Aggressive 50% RandomCrop(256) on 512px

**stage:** `archived`  ·  **outcome:** `negative`

Early SeaSlice-Pro training recipes using MixUp=0.25 (v2, 807K) or 50% RandomCrop(256) on 512px inputs (v1, 272K).

## Thesis
Standard image classification/restoration MixUp and aggressive cropping might regularize small UIEB training.

## Key risks
MixUp corrupts physically consistent Beer-Lambert background/color distributions (v2 dropped to val 22.91); aggressive 256 crop breaks Stage-1 global water context (v1 plateaued at val 23.24 and overfit).

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

