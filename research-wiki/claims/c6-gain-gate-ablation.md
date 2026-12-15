---
type: claim
node_id: claim:c6-gain-gate-ablation
name: "C6 [Unproven / Confounded]: Noise Gain-Gate (-log T) Directly Improves SeaSlice Accuracy"
description: "Current v0 gain-gate ablation compares a5_no_gate (24.54K, includes TO-Scan) against a4_none (21.38K, no TO-Scan); clean single-factor ablation is missing."
node_type: claim
status: unproven
provenance: "outputs/uieb_a5_no_gate/DONE.json, outputs/uieb_seaslice_tiny/DONE.json"
tags: ["unproven", "confounded", "ablation-needed"]
date: 2026-12-06
added: 2026-12-06T08:49:23Z
---

# C6 [Unproven / Confounded]: Noise Gain-Gate (-log T) Directly Improves SeaSlice Accuracy

**status:** `unproven`

## Statement
Removing gain gate in SeaSlice-Tiny gave 22.943 dB vs a4_none 23.205 dB (-0.262 dB), OR +0.097 dB vs TO-Scan baseline uieb_seaslice_tiny (22.846 dB); no clean no-Gain-FiLM ablation exists on a4_none or SeaSlice-Pro.

## Honest scope
Cannot claim -0.262 dB causal gain from Gain-Gate until clean single-factor ablation on pure-conv Tiny and SeaSlice-Pro is run.

## Evidence chain
outputs/uieb_a5_no_gate/DONE.json & uieb_seaslice_tiny/DONE.json show 24.54K TO-Scan confound.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

