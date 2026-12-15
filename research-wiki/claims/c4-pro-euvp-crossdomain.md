---
type: claim
node_id: claim:c4-pro-euvp-crossdomain
name: "C4: SeaSlice-Pro v4b (295.75K) Excels on EUVP-s, EUVP-d & LSUI->EUVP-s Zero-Shot"
description: "With 6.3x fewer params than MambaCue (1.866M), v4b wins 4/5 metrics on both EUVP-s and EUVP-d and transfers zero-shot from LSUI to EUVP-s at 27.751 dB."
node_type: claim
status: drafted
provenance: "outputs/versions/v4b_pro_296k_spectral_reg/eval_256.json, eval_tta.json"
tags: ["seaslice-pro", "v4b", "euvp", "zeroshot", "confirmed"]
date: 2026-12-06
added: 2026-12-06T08:49:22Z
---

# C4: SeaSlice-Pro v4b (295.75K) Excels on EUVP-s, EUVP-d & LSUI->EUVP-s Zero-Shot

**status:** `drafted`

## Statement
SeaSlice-Pro v4b (295.75K) beats MambaCue (1.866M) on EUVP-s (27.74 vs 25.75 dB, 0.8876 vs 0.8400 SSIM, 127.0 vs 203.0 MSE, 0.4049 vs 0.3435 UCIQE), beats MambaCue on EUVP-d (22.93 vs 22.67 dB, 0.9144 vs 0.9112 SSIM, 500.4 vs 541.0 MSE, 0.3444 vs 0.3110 UCIQE), and reaches 27.751 / 0.8775 zero-shot from LSUI weights on EUVP-s.

## Honest scope
Restricted strictly to EUVP-s, EUVP-d, and LSUI->EUVP-s cross-domain transfer; does NOT hold on LSUI (-0.91 dB) or UFO PSNR (-0.75 dB).

## Evidence chain
outputs/versions/v4b_pro_296k_spectral_reg/eval_256.json & eval_tta.json verified.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

