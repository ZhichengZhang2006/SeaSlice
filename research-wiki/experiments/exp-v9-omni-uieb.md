---
type: experiment
node_id: exp:exp-v9-omni-uieb
title: "v9_omni_scratch (294.41K, 2.031G MACs) Single-Dataset UIEB + All 3 No-Ref + TTA"
idea_id: "idea:omni-wavelet-lut"
verdict: partial
confidence: medium
date: "2026-12-07"
hardware: "RTX 5070 Laptop 8GB (bf16, bs=12, VGG@128)"
duration: "38.5m (100ep UIEB)"
provenance: "outputs/versions/v9_omni_scratch/uieb/{DONE,eval_full,eval_best_ssim,eval_unpaired_tta}.json"
added: 2026-12-07T06:23:31Z
tags: ["v9", "uieb", "u45-best", "ch60-best", "euvp-unp-best"]
---

# v9_omni_scratch (294.41K, 2.031G MACs) Single-Dataset UIEB + All 3 No-Ref + TTA

**verdict:** `partial`  ·  **confidence:** `medium`  ·  tests `idea:omni-wavelet-lut`

## Metrics
UIEB (100ep): best.pt 23.7987/0.9149/MSE 442.75/LPIPS 0.1064; zero-shot ->LSUI 21.643/0.8477, ->EUVP-s 19.502/0.7764. All-time project records on ALL 3 no-ref sets: U45 NIQE 3.9761 (best_ssim; best.pt 4.0508) / UIQM 3.1868 / UCIQE 0.4194 (+TTA); CH60 NIQE 5.2234 (+TTA 5.2133); EUVP_unp NIQE 4.1976 / UIQM 2.8597 / UCIQE 0.3822 (+TTA).

## Reasoning
Best no-reference perceptual naturalness (NIQE < 4.0 on U45, 5.213 on CH60) with 46% fewer MACs than v4b, though paired UIEB PSNR lags v4b & v10.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

