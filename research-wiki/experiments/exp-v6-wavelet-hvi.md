---
type: experiment
node_id: exp:exp-v6-wavelet-hvi
title: "v6_wavelet_hvi (290.92K) Complete Wave 1-3 (UIEB, UFO, LSUI, Zero-Shot, No-Ref)"
idea_id: "idea:wavelet-hvi-mdta"
verdict: partial
confidence: medium
date: "2026-12-07"
hardware: "RTX 5070 Laptop 8GB (bf16, bs=10, VGG@128)"
duration: "UIEB 42.7m + UFO 61.5m + LSUI 108.2m"
provenance: "outputs/versions/v6_wavelet_hvi/{uieb,ufo,lsui}/eval_full.json"
added: 2026-12-07T06:23:31Z
tags: ["v6", "wavelet", "u45", "lsui", "ufo", "uieb"]
---

# v6_wavelet_hvi (290.92K) Complete Wave 1-3 (UIEB, UFO, LSUI, Zero-Shot, No-Ref)

**verdict:** `partial`  ·  **confidence:** `medium`  ·  tests `idea:wavelet-hvi-mdta`

## Metrics
UIEB (80ep): 23.8481/0.9158/448.49 (UIEB->LSUI 21.8899/0.8512, ->EUVP-s 19.6332/0.7793). UFO (80ep): 27.7363/0.8775/139.96. LSUI (50ep): 29.3330/0.9249/130.79 (LPIPS 0.0904, best_ep=50 still climbing). No-ref (UIEB): U45 NIQE 4.0028 Ent 7.5649 UIQM 3.1661; CH60 NIQE 5.3026; EUVP_unp NIQE 4.2336 Ent 7.3053.

## Reasoning
Strong U45 & zero-shot generalization; 50ep LSUI stayed below v4b 100ep (30.493).

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

