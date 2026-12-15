---
type: experiment
node_id: exp:exp-v10-recurrent-uieb
title: "v10_recurrent_unshuffle (290.27K, T=3) Single-Dataset UIEB + Zero-Shot + No-Ref"
idea_id: "idea:recurrent-unshuffle"
verdict: yes
confidence: medium
date: "2026-12-07"
hardware: "RTX 5070 Laptop 8GB (bf16, bs=12, VGG@128)"
duration: "80.8m (140ep UIEB)"
provenance: "outputs/versions/v10_recurrent_unshuffle/uieb/{DONE,eval_full,eval_best_ssim,eval_unpaired_tta}.json"
added: 2026-12-07T06:23:31Z
tags: ["v10", "uieb-sota", "recurrent", "zeroshot", "entropy-best"]
---

# v10_recurrent_unshuffle (290.27K, T=3) Single-Dataset UIEB + Zero-Shot + No-Ref

**verdict:** `yes`  ·  **confidence:** `medium`  ·  tests `idea:recurrent-unshuffle`

## Metrics
UIEB (best == best_ssim @Ep70): 24.6175 dB (+0.24 vs MambaCue 24.38, +0.56 vs v4b best.pt 24.06), SSIM 0.9181, MSE 381.32 (-44.3 vs v4b 425.58), LPIPS 0.1042. Zero-shot UIEB->LSUI 22.1473/0.8513 (all-time record). No-ref: U45 Ent 7.5879 (> MambaCue 7.5508), CH60 Ent 7.3570 (+TTA > MambaCue 7.3471) / UIQM 2.2257, EUVP_unp Ent 7.3160 / UIQM 2.8642 / UCIQE 0.3830; TTA improved NIQE on all 3 no-ref sets (raw NIQE 4.365/5.519 lags v9 3.976/5.213).

## Reasoning
Sets all-time project paired UIEB PSNR/MSE, zero-shot LSUI, and no-ref Entropy records without checkpoint-selection ambiguity (best == best_ssim). Confidence=medium pending remaining 4 paired datasets.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

