---
type: experiment
node_id: exp:exp-pilot-p1-p2
title: "Pilot P1 Low-Frequency Dominance & Pilot P2 log_T SVD Rank-1 Verification"
idea_id: "idea:rank1-bilateral-physics"
verdict: yes
confidence: high
date: "2026-12-01"
hardware: "RTX 5070 Laptop 8GB"
duration: "~5 min"
provenance: "outputs/pilot_p1_lowfreq.json, outputs/pilot_p2_svd.json"
added: 2026-12-06T08:49:18Z
tags: ["pilot", "physics", "svd", "low-frequency"]
---

# Pilot P1 Low-Frequency Dominance & Pilot P2 log_T SVD Rank-1 Verification

**verdict:** `yes`  ·  **confidence:** `high`  ·  tests `idea:rank1-bilateral-physics`

## Metrics
P1 (1/16 low-freq GT swap MSE removed): UIEB 89.2% (16.92->28.45 dB), LSUI 85.1% (17.70->28.61 dB), EUVP-d 93.6% (15.82->28.70 dB), UFO 75.4% (20.41->27.59 dB). P2 (log_T rank-1 squared energy): UIEB 99.05% +- 0.95% (N=89, sigma1/sum=90.66%), LSUI 99.02% +- 1.05% (N=428, sigma1/sum=90.53%).

## Reasoning
Mechanically verified in both raw JSON files; strongly establishes low-freq dominance across 4 benchmarks and near-rank-1 log_T across 517 images.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

