---
type: claim
node_id: claim:c9-pro-realtime-4k
name: "C9 [Refuted]: SeaSlice-Pro (v4b/v5) Achieves Real-Time High-Resolution (1080p/4K) Inference"
description: "Directly disproved by speed_benchmark.json: v4b runs 2.5 fps @1080p and OOMs at 4K; v5 runs 1.2 fps @1080p and OOMs at 4K."
node_type: claim
status: refuted
provenance: "outputs/speed_benchmark.json"
tags: ["refuted", "speed", "4k", "oom"]
date: 2026-12-06
added: 2026-12-06T08:49:24Z
---

# C9 [Refuted]: SeaSlice-Pro (v4b/v5) Achieves Real-Time High-Resolution (1080p/4K) Inference

**status:** `refuted`

## Statement
SeaSlice-Pro v4b (295.75K) and v5 (297.96K) run at 9.93ms and 18.10ms at 256x256 fp32, but drop to 403.38ms (2.5 fps) and 813.11ms (1.2 fps) at 1080p fp16 and hit CUDA OOM at 4K (3840x2160) on RTX 5070 8GB.

## Honest scope
Must cleanly separate Real-Time 4K Tier (SeaSlice-Tiny, 30.4 fps @4K) from 256px Lightweight Accuracy Tier (SeaSlice-Pro, 100.7 fps @256 fp32) and never report MACs alongside baseline FLOPs without 2x conversion.

## Evidence chain
outputs/speed_benchmark.json lines 105-196 verified.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

