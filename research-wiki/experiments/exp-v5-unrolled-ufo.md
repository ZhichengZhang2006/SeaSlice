---
type: experiment
node_id: exp:exp-v5-unrolled-ufo
title: "SeaSlice-Pro v5 (297.96K, n_steps=2 Unrolled) on UFO-120"
idea_id: "idea:pro-spectral-spatial"
verdict: partial
confidence: low
date: "2026-12-03"
hardware: "RTX 5070 Laptop 8GB"
duration: "14 epochs (stopped early)"
provenance: "outputs/versions/v5_pro_298k_unrolled/ufo/eval_256.json"
added: 2026-12-06T08:49:19Z
tags: ["v5", "ufo", "unrolled", "single-dataset"]
---

# SeaSlice-Pro v5 (297.96K, n_steps=2 Unrolled) on UFO-120

**verdict:** `partial`  ·  **confidence:** `low`  ·  tests `idea:pro-spectral-spatial`

## Metrics
Warm-started from v4b/ufo, best@Ep10: val 28.068/0.8814; test@256: PSNR 27.8586 / SSIM 0.8798 (> MambaCue 0.8794) / MSE 129.500 / LPIPS 0.1116; 7.558G MACs (~15.12G FLOPs), 18.1ms@256, 1.2fps@1080p.

## Reasoning
Tiny +0.0004 SSIM improvement (PSNR slightly dropped 27.867->27.859) on a single dataset with 2x MACs (~15.1G FLOPs); insufficient evidence for multi-dataset generalization claim.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

