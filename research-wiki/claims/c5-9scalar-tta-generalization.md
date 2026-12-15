---
type: claim
node_id: claim:c5-9scalar-tta-generalization
name: "C5 [Needs Archive & Narrowing]: 9-Scalar Test-Time Physics Calibration Improves All Unseen Domains"
description: "Partially supported: verified freeze-weights unit test and positive TTA on v4b EUVP-d/CH60 and v8 all 3 no-ref sets, but v0 5-domain JSON is missing and v4b/v6/v7 show mixed/negative TTA on close domains."
node_type: claim
status: drafted
provenance: "outputs/versions/v4b_pro_296k_spectral_reg/eval_tta.json, v8_neural_lut_strip/uieb/eval_unpaired_tta.json"
tags: ["tta", "partial", "needs-evidence"]
date: 2026-12-06
added: 2026-12-06T08:49:22Z
---

# C5 [Needs Archive & Narrowing]: 9-Scalar Test-Time Physics Calibration Improves All Unseen Domains

**status:** `drafted`

## Statement
Freezing 100% network weights to optimize only 9 global optical scalars improves severely domain-shifted sets on v4b (EUVP-d 20.666->20.702 dB, CH60 NIQE 6.036->6.029) and consistently improves v8 across U45, CH60, and EUVP_unpaired, at 70-593 ms/img overhead.

## Honest scope
Must weaken claim: (1) v0 5-domain TTA gains (LSUI +0.308 dB etc.) currently lack saved JSON artifact (path_missing in precheck -> must re-run); (2) on two-stage coupled models v4b/v6/v7, Stage-2 dilutes 9-scalar control and slightly drops close-domain or U45 NIQE.

## Evidence chain
eval_tta.json (v4b), eval_unpaired_tta.json (v6/v7/v8) verified; uieb_a4_none/eval_tta.json missing.

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

