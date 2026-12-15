---
type: claim
node_id: claim:c2-tiny-21k-realtime-4k
name: "C2: SeaSlice-Tiny (21.38K) Delivers Superior Accuracy & Real-Time 1080p/4K Inference"
description: "21.38K pure-conv SeaSlice-Tiny reaches 23.205 dB on UIEB while running 129.4 fps @1080p and 30.4 fps @4K (fp16) on RTX 5070."
node_type: claim
status: drafted
provenance: "outputs/uieb_a4_none/DONE.json, outputs/speed_benchmark.json"
tags: ["seaslice-tiny", "realtime", "4k", "1080p", "confirmed"]
date: 2026-12-06
added: 2026-12-06T08:49:21Z
---

# C2: SeaSlice-Tiny (21.38K) Delivers Superior Accuracy & Real-Time 1080p/4K Inference

**status:** `drafted`

## Statement
At 21,381 params and 0.0723G MACs, SeaSlice-Tiny reaches 23.205 dB / 0.9037 SSIM on UIEB (+3.92 dB vs TinyUNet 33.06K, +4.33 dB vs ShallowUWnet 339.41K) and runs at 1.81ms @256 fp32, 129.4 fps @1080p fp16 (348MB), and 30.4 fps @4K fp16 (1354MB), whereas ShallowUWnet OOMs at 4K and TinyUNet runs 8.3 fps.

## Honest scope
Applies STRICTLY to single-stage SeaSlice-Tiny / SeaSlice-Base (42.53K, 30.3 fps @4K). Must NEVER be extrapolated to two-stage SeaSlice-Pro v4b/v5. Fix report typo (1.81ms fp32, not 5.57ms).

## Evidence chain
outputs/uieb_*/DONE.json and outputs/speed_benchmark.json verified.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

