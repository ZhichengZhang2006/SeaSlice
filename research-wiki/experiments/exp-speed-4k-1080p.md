---
type: experiment
node_id: exp:exp-speed-4k-1080p
title: "Full-Resolution Speed, MACs & VRAM Benchmark (v0 through v10 + Baselines)"
idea_id: "idea:rank1-bilateral-physics"
verdict: partial
confidence: high
date: "2026-12-07"
hardware: "RTX 5070 Laptop 8GB"
duration: "10-model controlled sweep"
provenance: "outputs/speed_benchmark.json"
added: 2026-12-07T06:23:31Z
tags: ["speed", "4k", "1080p", "vram", "v6-v10"]
---

# Full-Resolution Speed, MACs & VRAM Benchmark (v0 through v10 + Baselines)

**verdict:** `partial`  ·  **confidence:** `high`  ·  tests `idea:rank1-bilateral-physics`

## Metrics
SeaSlice-Tiny (21.38K, 0.072G MACs): 1080p fp16 110.1 fps (9.08ms), 4K fp16 27.9 fps (1353.5MB). Pro v4b (295.75K, 3.744G MACs): 1080p 2.2 fps, 4K OOM. v6 (290.92K, 3.518G): 1080p 1.9 fps, 4K OOM. v7 (259.10K, 2.696G): 1080p 1.9 fps, 4K OOM. v8 (285.08K, 3.009G): 1080p 1.7 fps, 4K OOM. v9 (294.41K, 2.031G MACs ~= 4.06G FLOPs): lowest Pro MACs (-46% vs v4b), 1080p 2.3 fps, 4K OOM. v10 (290.27K, 4.712G): 1080p 1.6 fps, FIRST two-stage model to run 4K fp16 without OOM (2740.96ms, 0.4 fps, 5939.2MB VRAM).

## Reasoning
Establishes exact Pareto frontier: Tiny/Base give real-time 4K; v9 cuts Pro MACs by 46%; v10 eliminates 4K OOM on 8GB VRAM via PixelUnshuffle(2).

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

