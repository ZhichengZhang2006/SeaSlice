---
type: experiment
node_id: exp:exp-v8-neural-lut-strip
title: "v8_neural_lut_strip (285.08K) Exploratory Wave 1 (UIEB, Zero-Shot, 3 No-Ref + TTA)"
idea_id: "idea:spatial-3dlut-strip"
verdict: partial
confidence: medium
date: "2026-12-06"
hardware: "RTX 5070 Laptop 8GB (bf16, bs=10, VGG@128)"
duration: "UIEB 44.5m (UFO running, LSUI pending)"
provenance: "outputs/versions/v8_neural_lut_strip/uieb/{eval_full.json,eval_best_ssim.json,eval_unpaired_tta.json}"
added: 2026-12-06T08:49:21Z
tags: ["v8", "3dlut", "strip-attention", "ch60", "tta", "exploratory"]
---

# v8_neural_lut_strip (285.08K) Exploratory Wave 1 (UIEB, Zero-Shot, 3 No-Ref + TTA)

**verdict:** `partial`  ·  **confidence:** `medium`  ·  tests `idea:spatial-3dlut-strip`

## Metrics
UIEB (80ep scratch): 23.8864 / 0.9158 / MSE 445.21 / LPIPS 0.1046 (#1 among v6-v8). Zero-shot UIEB->LSUI: 21.6216/0.8487 (best_ssim 0.8504). No-ref (UIEB best): CH60 NIQE 5.2770 (project best among SeaSlice), Ent 7.3432, UCIQE 0.3919; U45 UCIQE 0.4195 (best among v4b/v6-v8), NIQE 4.0307; EUVP_unpaired UCIQE 0.3812, NIQE 4.2371. 9-scalar TTA improved ALL 3 no-ref sets (NIQE: U45 4.0307->4.0289, CH60 5.2770->5.2760, EUVP_unp 4.2371->4.2278; UCIQE all +).

## Reasoning
Best in-domain UIEB & CH60/color-richness paradigm among v6-v8, plus uniquely consistent positive TTA on all 3 no-ref sets. However UFO and LSUI Wave 2-3 runs are still in progress, so multi-dataset paired advantage is not yet established.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

