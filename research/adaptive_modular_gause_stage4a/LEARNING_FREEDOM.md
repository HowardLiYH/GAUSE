# Protection constraints and learning freedom

**Read-only same-state calculations.** Matching SGD/A-GEM supplies 5,760 saved snapshots with a next minibatch (1,920 Stage 2; 3,840 Stage 3). Recorded model parameters are read-only and checked for mutation. The actual next training minibatch, historical owner and original replay random tape reconstruct the observed gradients; norms and memory-gradient dot products match saved traces wherever recorded. No trial parameter vector or optimization trajectory is committed.

For current raw gradient g, inherited projected/clipped directions v_with and v_without define normalized release value gᵀ(v_without−v_with)/||g||², with zero when g=0. “Meaningful” means ≥.01, fixed before the scans; it is a first-order diagnostic scale, not a 1% prediction-MSE guarantee. The protection set contains inactive tasks owned by the current learner. Removing one obligation changes the inherited sampling set. A second calculation averages full per-task FIFO gradients to separate this effect from sample reallocation. Capacity 32 reconstructs historical memory; capacity 16 is a same-state replay/assessment sensitivity, not a differently trained model.

## Central-threshold results

| Stage | Update | Returns | Replay slots | Obligations | Relief ≥.01 | Removal hurts | Receiver cost ≥.01 | Both adequate | Adequate + relief | Full opportunity | Causal candidate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stage2 | agem | changed | 16 | 423 | 172 | 5 | 41 | 3 | 0 | 0 | 0 |
| stage2 | agem | changed | 32 | 423 | 175 | 5 | 40 | 3 | 2 | 0 | 0 |
| stage2 | agem | unchanged | 16 | 424 | 140 | 6 | 33 | 3 | 0 | 0 | 0 |
| stage2 | agem | unchanged | 32 | 424 | 120 | 5 | 27 | 3 | 0 | 0 | 0 |
| stage2 | sgd | changed | 16 | 424 | 149 | 6 | 41 | 2 | 1 | 0 | 0 |
| stage2 | sgd | changed | 32 | 424 | 155 | 6 | 28 | 2 | 2 | 0 | 0 |
| stage2 | sgd | unchanged | 16 | 424 | 126 | 6 | 26 | 3 | 0 | 0 | 0 |
| stage2 | sgd | unchanged | 32 | 424 | 115 | 6 | 28 | 3 | 0 | 0 | 0 |
| stage3 | agem | changed | 16 | 841 | 337 | 2 | 54 | 0 | 0 | 0 | 0 |
| stage3 | agem | changed | 32 | 841 | 322 | 2 | 57 | 0 | 0 | 0 | 0 |
| stage3 | agem | unchanged | 16 | 841 | 312 | 2 | 42 | 0 | 0 | 0 | 0 |
| stage3 | agem | unchanged | 32 | 841 | 289 | 2 | 47 | 0 | 0 | 0 | 0 |
| stage3 | sgd | changed | 16 | 841 | 306 | 0 | 50 | 0 | 0 | 0 | 0 |
| stage3 | sgd | changed | 32 | 841 | 287 | 2 | 52 | 0 | 0 | 0 | 0 |
| stage3 | sgd | unchanged | 16 | 841 | 276 | 0 | 36 | 0 | 0 | 0 | 0 |
| stage3 | sgd | unchanged | 32 | 841 | 272 | 2 | 46 | 0 | 0 | 0 | 0 |


The table repeats geometric counts across thresholds only in the raw files; there is one geometric check per state/obligation/capacity, not three independent experiments. SGD rows apply hypothetical A-GEM directions to SGD-trained states, and should not be described as observed protection benefits.

At replay capacity 16, Stage 3 A-GEM release offers ≥.01 descent relief in 312/841 unchanged and 337/841 changed checks. Yet none has an adequate alternate. Stage 2 A-GEM has 140/424 and 172/423 relief checks, but at .50 no overlap with two adequate experts. At .75 there is one absolute-adequacy-plus-relief case per condition, both blocked by receiver retrieval. The complete joint criterion finds **zero opportunities across all three thresholds, both capacities, both update references and all eighteen environments**. This statement concerns sampled states only; intervening unsaved states were not reconstructed by training.

![Opportunity filters](figures/opportunity_filters.png)

## Receiving costs and aggregate geometry

Receiver cost compares its same-current-minibatch projected direction before/after adding the obligation, normalized by that receiver's gradient norm squared. This asks what learning restriction could move to the other expert; it does not predict its future assigned tasks. At capacity 16, A-GEM has receiver added cost ≥.01 in 74/847 Stage 2 and 96/1,682 Stage 3 checks. None is an executed or fully eligible handover, so these are general bottleneck diagnostics.

Removing an A-GEM obligation worsens donor descent in 11/847 Stage 2 and 4/1,682 Stage 3 A-GEM checks at capacity 16. This is consistent with rotating an aggregate halfspace, not evidence against the individual-constraint set-inclusion theorem. [Mathematics](MATHEMATICS.md) supplies explicit examples. No negative remaining-task dots were found in this capacity-16 A-GEM table after removal; multiple-obligation states are sparse (30 and 12 respectively), so that observation is not a guarantee. [Full geometric quantiles](results/tables/geometry_summary.csv) and task-mean sensitivities remain available.

## Opportunity definition and phases

A full opportunity requires the actual current learning recipient to be the incumbent of a different inactive task, both experts adequate, acceptable receiver-relative loss, useful release and unique EMA retrieval of the receiver. Causal verification is then reported separately. Owner-repair and weak relative-only alternatives do not count as release of redundant protection. An absolute-only sensitivity still finds no retrievable useful release in matching + A-GEM at the loosest threshold with capacity 16.

[Per-environment counts](results/tables/opportunity_by_environment.csv) retain every zero environment. [Phase counts](results/tables/opportunity_by_phase.csv) separate acquisition, unchanged returns and changed-A adaptation. Full opportunities are zero in every phase, hence their observed duration is zero. Nonzero redundancy episodes and their sampling gaps are described in [capability analysis](OFFLINE_REDUNDANCY.md); they must not be relabeled as transfer-opportunity durations.

**Interpretation:** constraints really can restrict local learning, but the available backup, release value and retrieval conditions do not coincide here. Reducing projection alone is not evidence of improved continual learning. The natural mathematical next question—paying to create a backup—would be active migration, with different costs and established consolidation prior art; it remains unimplemented and unauthorized.
