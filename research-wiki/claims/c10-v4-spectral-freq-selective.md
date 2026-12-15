---
type: claim
node_id: claim:c10-v4-spectral-freq-selective
name: "C10 [Refuted]: v4 SpectralBlock Learns Frequency-Selective Global Convolution Filters"
description: "Code inspection of seaslice/pro_model.py proves SpectralBlock applies identical freq-independent 1x1 weights across all FFT bins, collapsing linearly to 1x1 spatial mixing."
node_type: claim
status: refuted
provenance: "seaslice/pro_model.py"
tags: ["refuted", "spectral", "math-audit"]
date: 2026-12-06
added: 2026-12-06T08:49:24Z
---

# C10 [Refuted]: v4 SpectralBlock Learns Frequency-Selective Global Convolution Filters

**status:** `refuted`

## Statement
SpectralBlock in v4b computes rfft2 -> Conv1x1 -> GELU -> Conv1x1 -> irfft2 with weights independent of spatial frequency (u, v); its linear operator reduces to a spatial 1x1 pointwise transform, and no ablation isolates SpectralBlock's effect.

## Honest scope
Must NOT claim frequency-selective filtering for v4b SpectralBlock; use frequency-varying ImplicitSpectralFilter (v7) or Wavelet-MDTA / Strip-LUT (v6/v8) instead.

## Evidence chain
Static verification of seaslice/pro_model.py lines 117-137.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

