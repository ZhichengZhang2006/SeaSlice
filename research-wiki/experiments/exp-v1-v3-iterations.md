---
type: experiment
node_id: exp:exp-v1-v3-iterations
title: "SeaSlice-Pro Early Iterations v1-v3 (MixUp, BigCrop, 4-Scale MDTA)"
idea_id: "idea:mixup-and-bigcrop"
verdict: no
confidence: high
date: "2026-12-02"
hardware: "RTX 5070 Laptop 8GB"
duration: "v1-v3 iterative runs"
provenance: "outputs/versions/v1_pro_272k_2scale, v2_pro_807k_mixup, v3_pro_294k_4scale_mdta"
added: 2026-12-06T08:49:19Z
tags: ["v1", "v2", "v3", "negative-result", "overfitting"]
---

# SeaSlice-Pro Early Iterations v1-v3 (MixUp, BigCrop, 4-Scale MDTA)

**verdict:** `no`  ·  **confidence:** `high`  ·  tests `idea:mixup-and-bigcrop`

## Metrics
v1 (272K, 50% RandomCrop 256 on 512px): val 23.244@90, test ~23.67/0.9092 then overfit. v2 (807K, MixUp 0.25): val 22.91@110 (exceeded 300K cap). v3 (293.74K, 4-scale + H/8 MDTA): UIEB 24.034/0.9149/433.34, UFO 27.890/0.8789/129.22, slow 35.9ms.

## Reasoning
Clearly establishes that MixUp harms underwater color, aggressive 256px cropping breaks Stage-1 context, and H/8 MDTA bottlenecks speed while starving full-res width (H=16).

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

