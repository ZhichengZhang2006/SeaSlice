---
type: claim
node_id: claim:c8-v6-v8-surpass-v4b
name: "C8 [Unproven / In Progress]: Exploratory Paradigms v6-v8 Outperform v4b Across Multiple Datasets"
description: "v6/v8 already outperform v4b on no-reference U45/CH60 after 80 scratch epochs, but trail v4b on UIEB/UFO paired metrics and Wave 2-3 (UFO v8, LSUI v6-v8) + speed benchmarks are incomplete."
node_type: claim
status: unproven
provenance: "outputs/versions/v6_wavelet_hvi, v7_implicit_spectral_hyper, v8_neural_lut_strip"
tags: ["exploratory", "v6", "v7", "v8", "pending"]
date: 2026-12-06
added: 2026-12-06T08:49:23Z
---

# C8 [Unproven / In Progress]: Exploratory Paradigms v6-v8 Outperform v4b Across Multiple Datasets

**status:** `unproven`

## Statement
In 80-epoch scratch runs with VGG@128, v6 surpasses v4b on U45 NIQE (4.0028 vs 4.0677) and Entropy (7.5649 vs 7.5488) and cross-domain UIEB->LSUI (21.890), while v8 surpasses v4b on CH60 NIQE (5.2770 vs 5.3219) and U45 UCIQE (0.4195). However v4b leads UIEB (24.529 vs 23.886) and UFO (27.867 vs 27.736), and v7 lags on both.

## Honest scope
Unproven across multiple paired datasets until Wave 2 (v8/ufo) and Wave 3 (LSUI) complete, plus equal-epoch / hybrid v9 comparison and speed_benchmark measurements.

## Evidence chain
v6/v7/v8 Wave 1-2 eval_full.json verified; LSUI runs not yet completed.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

