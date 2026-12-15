---
type: claim
node_id: claim:c3-toscan-improves-bilateral
name: "C3 [Refuted]: 1D Transmittance-Ordered Scanning (TO-Scan) Improves UIE Bilateral Filtering"
description: "Claim refuted by v0 ablation: all 1D TO-Scan variants lose 0.20-0.36 dB vs pure 2D conv a4_none."
node_type: claim
status: refuted
provenance: "outputs/uieb_a4_none/DONE.json, outputs/uieb_seaslice_tiny/DONE.json"
tags: ["refuted", "toscan", "negative-result"]
date: 2026-12-06
added: 2026-12-06T08:49:22Z
---

# C3 [Refuted]: 1D Transmittance-Ordered Scanning (TO-Scan) Improves UIE Bilateral Filtering

**status:** `refuted`

## Statement
Symmetric ablation on UIEB falsifies 1D transmittance-ordered scanning: pure 2D conv a4_none (21.38K, 23.205 dB / 0.9037) outperforms mip_asc (24.55K, 23.006), raster (24.55K, 22.924), and mip_desc (24.55K, 22.846).

## Honest scope
Empirical negative finding on UIEB Stage-1 bilateral network; directly motivates abandoning 1D scan lines in favor of 2D multi-scale / spectral / wavelet modules.

## Evidence chain
outputs/uieb_a4_{none,mip_asc,raster}/DONE.json and uieb_seaslice_tiny/DONE.json verified.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

