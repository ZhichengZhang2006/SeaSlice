---
type: experiment
node_id: exp:exp-v4a-v4b-5datasets
title: "SeaSlice-Pro v4a & v4b Across All 5 Paired Datasets + U45/CH60 + TTA"
idea_id: "idea:pro-spectral-spatial"
verdict: partial
confidence: medium
date: "2026-12-03"
hardware: "RTX 5070 Laptop 8GB"
duration: "~10h across 5 datasets"
provenance: "outputs/versions/v4b_pro_296k_spectral_reg/{eval_256.json,eval_native.json,eval_tta.json,scorecard.json}"
added: 2026-12-06T08:49:19Z
tags: ["v4a", "v4b", "5datasets", "scorecard", "tta"]
---

# SeaSlice-Pro v4a & v4b Across All 5 Paired Datasets + U45/CH60 + TTA

**verdict:** `partial`  ·  **confidence:** `medium`  ·  tests `idea:pro-spectral-spatial`

## Metrics
v4b (295.75K, @256): UIEB best_ssim 24.5286/0.9195/425.58 (best.pt 24.0574/0.9167/439.30); LSUI 30.4962/0.9295/112.93; UFO 27.8666/0.8794/130.03; EUVP-s 27.7352/0.8876/127.01 (UCIQE 0.4049); EUVP-d 22.9335/0.9144/500.41 (UCIQE 0.3417, best 0.3444). Zero-shot LSUI->EUVP-s: 27.751/0.8775. No-ref: U45 NIQE 4.0677 UCIQE 0.4134 Ent 7.5488 (v4a Ent 7.5748); CH60 NIQE 5.3219 UCIQE 0.3929 Ent 7.3286 (v4a 7.3602). Scorecard vs MambaCue: 15 WIN / 1 TIE / 14 LOSS (50.0%; 15/26=57.7% ex-UIQM). TTA on lsui_cont: EUVP-d +0.036 dB, CH60 NIQE 6.036->6.029, but UIEB/UFO/EUVP-s -0.05~-0.10 dB.

## Reasoning
Strong wins on EUVP-s (4/5), EUVP-d (4/5), and LSUI->EUVP-s zero-shot with 6.3x fewer params than MambaCue, plus partial U45 wins. However, fails 80% target (50% overall), trails MambaCue on LSUI (-0.91 dB) & UFO PSNR (-0.75 dB), UIEB 24.53 vs 24.06 depends on best_ssim vs best.pt selection, and SpectralBlock 1x1 FFT conv is not frequency-selective.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

