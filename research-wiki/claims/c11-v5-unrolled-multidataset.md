---
type: claim
node_id: claim:c11-v5-unrolled-multidataset
name: "C11 [Refuted / Insufficient]: v5 Weight-Shared Unrolling Boosts Multi-Dataset Performance Efficiently"
description: "v5 was evaluated only on UFO-120 (10-ep warm-start, +0.0004 SSIM, -0.008 dB PSNR) at 2x MACs (7.56G ~= 15.1G FLOPs) and 1.2 fps @1080p."
node_type: claim
status: unproven
provenance: "outputs/versions/v5_pro_298k_unrolled/ufo/eval_256.json, outputs/speed_benchmark.json"
tags: ["unproven", "v5", "efficiency-tradeoff"]
date: 2026-12-06
added: 2026-12-06T08:49:24Z
---

# C11 [Refuted / Insufficient]: v5 Weight-Shared Unrolling Boosts Multi-Dataset Performance Efficiently

**status:** `unproven`

## Statement
Two-step weight-shared unrolling (297.96K) reached 27.8586 dB / 0.8798 SSIM / 0.1116 LPIPS on UFO-120 after 10 warm-start epochs (+0.0004 SSIM vs v4b 0.8794), while doubling compute to 7.558G MACs (~15.12G FLOPs, near MambaCue 18.33G FLOPs) with zero results on UIEB, LSUI, EUVP, or no-ref sets.

## Honest scope
Insufficient to claim multi-dataset benefit or favorable efficiency-accuracy tradeoff.

## Evidence chain
v5/ufo/eval_256.json and speed_benchmark.json verified.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

