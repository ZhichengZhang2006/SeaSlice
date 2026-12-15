---
type: claim
node_id: claim:c1-lowfreq-rank1-physics
name: "C1: Underwater Degradation Is Low-Freq Dominated & log_T Is ~99% Rank-1"
description: "1/16 low-freq GT swap removes 75.4-93.6% MSE; unconstrained log_T has 99.02-99.05% rank-1 SVD energy and rank-1 constraint outperforms unconstrained 6-ch and 12-ch affine grids."
node_type: claim
status: drafted
provenance: "outputs/pilot_p1_lowfreq.json, outputs/pilot_p2_svd.json, outputs/uieb_a4_none/DONE.json"
tags: ["physics", "rank1", "pilot", "confirmed"]
date: 2026-12-06
added: 2026-12-06T08:49:21Z
---

# C1: Underwater Degradation Is Low-Freq Dominated & log_T Is ~99% Rank-1

**status:** `drafted`

## Statement
Replacing only 1/16 low-frequency components removes 89.2% (UIEB), 85.1% (LSUI), 93.6% (EUVP-d), and 75.4% (UFO) of MSE; unconstrained log_T captures 99.05% (UIEB) and 99.02% (LSUI) rank-1 SVD energy; rank-1 SeaSlice-Tiny (21.38K, 23.205 dB) beats unconstrained full_t (23.72K, 22.645 dB) and affine (25.31K, 22.582 dB).

## Honest scope
Verified empirically across 4 datasets (P1), 2 datasets (P2), and UIEB single-seed ablation (v0). Does NOT claim exact linear Beer-Lambert holds pixel-wise in severe caustics/refraction without sparse delta.

## Evidence chain
Pilot P1 & P2 JSONs verified; v0 DONE.json verified. Provisional self-assessment (no external Codex verdict yet).

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

