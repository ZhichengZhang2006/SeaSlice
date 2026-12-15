---
type: claim
node_id: claim:c7-pro-uieb-and-noref
name: "C7 [Scope Narrowed]: SeaSlice-Pro Outperforms MambaCue on UIEB PSNR & Real No-Reference U45/CH60"
description: "Partially supported: v4b best_ssim hits 24.53 on UIEB (but best.pt=24.06, SSIM/MSE lose); v6 sets best U45 (NIQE 4.003, Ent 7.565) and v8 improves CH60 NIQE (5.277), but CH60 still trails MambaCue NIQE 5.194."
node_type: claim
status: drafted
provenance: "outputs/versions/v4b_pro_296k_spectral_reg/eval_256.json, v6_wavelet_hvi/uieb/eval_full.json, v8_neural_lut_strip/uieb/eval_full.json"
tags: ["uieb", "u45", "ch60", "partial", "checkpoint-sensitivity"]
date: 2026-12-06
added: 2026-12-06T08:49:23Z
---

# C7 [Scope Narrowed]: SeaSlice-Pro Outperforms MambaCue on UIEB PSNR & Real No-Reference U45/CH60

**status:** `drafted`

## Statement
Within <=300K params, v4b best_ssim reaches 24.529 dB on UIEB, v6 (UIEB 80ep) beats MambaCue on 3/4 U45 metrics (NIQE 4.0028, Entropy 7.5649, UCIQE 0.4106), and v8 reaches best CH60 NIQE among SeaSlice variants (5.2770) and highest U45 UCIQE (0.4195).

## Honest scope
Must not aggregate best_ssim/v4a/v5 across models in a single scorecard; UIEB best.pt (24.057 dB) trails MambaCue (24.38) & WWE-UIE (24.33); UIEB N=89 is single-seed; CH60 NIQE (5.277) still trails MambaCue (5.194) and WWE-UIE (5.030).

## Evidence chain
v4b eval_256.json, v6/v8 eval_full.json verified.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

