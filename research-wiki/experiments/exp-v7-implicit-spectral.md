---
type: experiment
node_id: exp:exp-v7-implicit-spectral
title: "v7_implicit_spectral_hyper (259.10K) Exploratory Wave 1-2 (UIEB, UFO, No-Ref)"
idea_id: "idea:implicit-spectral-hyper"
verdict: no
confidence: medium
date: "2026-12-06"
hardware: "RTX 5070 Laptop 8GB (bf16, bs=10, VGG@128)"
duration: "UIEB 45.2m + UFO ~69m"
provenance: "outputs/versions/v7_implicit_spectral_hyper/{uieb,ufo}/eval_full.json"
added: 2026-12-06T08:49:20Z
tags: ["v7", "negative-result", "exploratory", "ufo", "uieb"]
---

# v7_implicit_spectral_hyper (259.10K) Exploratory Wave 1-2 (UIEB, UFO, No-Ref)

**verdict:** `no`  ·  **confidence:** `medium`  ·  tests `idea:implicit-spectral-hyper`

## Metrics
UIEB (80ep scratch): 23.6323 / 0.9131 / MSE 484.10 / LPIPS 0.1081. Zero-shot UIEB->LSUI: 21.5029/0.8476; ->EUVP-s: 19.4308/0.7764. UFO (80ep scratch): 27.5654 / 0.8746 / MSE 139.29 / LPIPS 0.1190. No-ref: U45 NIQE 4.0726 UCIQE 0.4151; CH60 NIQE 5.3469 Ent 7.3404.

## Reasoning
Consistently trails both v6 and v8 across paired UIEB/UFO, zero-shot LSUI/EUVP-s, and no-reference U45/CH60 NIQE; rank-6 spectral filter + K=4 dynamic convs harder to optimize in <=300K budget.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

