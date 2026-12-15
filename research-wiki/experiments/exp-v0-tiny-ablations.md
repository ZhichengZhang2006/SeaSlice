---
type: experiment
node_id: exp:exp-v0-tiny-ablations
title: "v0 SeaSlice-Tiny (21.38K) UIEB Ablations & Verified 8-Domain TTA Suite"
idea_id: "idea:rank1-bilateral-physics"
verdict: yes
confidence: high
date: "2026-12-07"
hardware: "RTX 5070 Laptop 8GB"
duration: "12 runs + 8-domain TTA eval"
provenance: "outputs/uieb_*/DONE.json, outputs/uieb_a4_none/eval_base.json, outputs/uieb_a4_none/eval_tta.json"
added: 2026-12-07T06:23:30Z
tags: ["v0", "ablation", "toscan", "tiny", "tta-verified"]
---

# v0 SeaSlice-Tiny (21.38K) UIEB Ablations & Verified 8-Domain TTA Suite

**verdict:** `yes`  ·  **confidence:** `high`  ·  tests `idea:rank1-bilateral-physics`

## Metrics
uieb_a4_none (21.38K): UIEB 23.205/0.9037 (eval_256 23.395/0.9069); beats TinyUNet (19.290), ShallowUWnet (18.879), full_t (22.645), affine (22.582), and TO-Scan (22.846-23.006). Verified 9-scalar TTA JSON (eval_base vs eval_tta): LSUI 21.526->21.818 (+0.292 dB), UFO 19.442->19.628 (+0.186 dB), EUVP-s 19.491->19.605 (+0.114 dB), EUVP-d 17.987->18.079 (+0.092 dB), plus UCIQE gains on U45/CH60/EUVP_unpaired.

## Reasoning
v0 8-domain TTA raw evidence gap is now closed in eval_base.json & eval_tta.json. Note a5_no_gate (24.54K TO-Scan) still has a confound vs a4_none (21.38K).

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

