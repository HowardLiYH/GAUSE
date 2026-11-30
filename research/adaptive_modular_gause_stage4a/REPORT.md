# Stage 4A final report: population-aware retention responsibility

**Completed offline analysis — 30 November 2026. Stage 4B has not started.**

**Independent recommendation: do not launch passive responsibility-transfer experiments on the current benchmark.** The idea is mathematically coherent under suitable competence and independence assumptions, but the saved matching populations almost never offer a backup when a protection obligation is costly. No sampled case passes the complete competence, release-value and unchanged-server retrieval requirements. Causal verification and task-version evidence introduce additional unresolved limits.

## What was done

Preserved the [directive](USER_STAGE4A_DIRECTIVE.md), prior README and hashes of 7,053 prior files. Inspected **696 existing population trajectories**: 216 Stage 2 and 480 Stage 3, across six and twelve distinct environments respectively. Analyzed 28,536 deduplicated parameter snapshots, including 5,760 next-batch snapshots from the 144 matching SGD/A-GEM trajectories for read-only gradient counterfactuals. **Zero new training trajectories, zero committed parameter updates, zero handovers.** No allocator, update rule, server or historical artifact was modified.

The [analysis plan](ANALYSIS_PLAN.md) and scientific source lock preceded full calculations. The [independent audit](results/verification.json) recomputed 1,392 saved evaluator matrices, checked input/source hashes, reconstructed the earlier similarity result and checked raw-to-summary consistency. Eleven offline tests pass; they use vectors and saved snapshots, not new neural training. Resource use remains far below the two-CPU-hour ceiling; see the live [ledger](results/budget_ledger.json) and [accounting](RESOURCES.md).

## Findings

| Matching + A-GEM | Stage 2: six environments | Stage 3: twelve environments |
|---|---|---|
| Inactive current-capability records per threshold | 2,592 | 5,184 |
| Both adequate at .25 | 3 | 0 |
| Both adequate at .50 | 11 | 0 |
| Both adequate at .75 | 59 | 0 |
| Environments with any adequate redundancy | 1 / 6 | 0 / 12 |
| Owner learning another task: obligation checks (16 replay) | 847 | 1,682 |
| Checks with normalized descent relief ≥.01 | 312 | 649 |
| Adequate + relief at .75 | 2 | 0 |
| Also retrievable at .75 | 0 | 0 |
| Full joint opportunities, any threshold/capacity | 0 | 0 |


Counts combine return conditions only descriptively; detailed reports keep them separate and include SGD, all thresholds, memory sensitivities, zero environments and other historical arms. Records are not independent replications. All positive matching redundancy occurs in one Stage 2 environment and initialization. No conclusion about unsaved intervening states is claimed.

1. **The redundancy correction matters.** Equal errors were the wrong prerequisite. Across all Stage 2 population arms at .50 there are 193 unequal-adequate versus 25 similar-adequate records in the new deduplicated table. The legacy 143-of-19,872 count reproduces, but only 11 of those 143 are both adequate at .50. Correcting that screen still yields very little useful matching redundancy. [Capability analysis and duration](OFFLINE_REDUNDANCY.md).
2. **Protection can cost learning freedom, without creating a transfer opportunity.** Releasing an obligation often improves the current first-order direction; the expert that could take over is generally inadequate. At .75 two Stage 2 A-GEM checks have adequate copies and useful release, but EMA does not retrieve the receiver. These facts support separating capability, allocation, protection and serving. [Gradient analysis](LEARNING_FREEDOM.md).
3. **A small causal buffer is not a certificate.** At .50/n=16, Stage 2 A-GEM makes 37 alternate-adequacy declarations, 17 false against independent probes, and misses 5 of 25 true alternatives. At .75 Stage 3 makes 136 false declarations with no true alternate. Zero full candidates prevents a transfer trial here; it does not establish safety. [Causal verification](CAUSAL_VERIFICATION.md).
4. **The mathematical distinction is essential.** Removing an individual constraint enlarges an intersection of halfspaces. Removing a task from A-GEM can rotate the aggregate halfspace and worsen learning. Receiver bottlenecks, noisy verification and stale routing can defeat a seemingly safe transfer. Six explicit counterexamples and the finite-step limitation are provided. [Mathematics](MATHEMATICS.md).
5. **Versioned retention is not implemented by task-label memory.** Changed-A refresh can erase old-A evidence while old capability is still required. One EMA column cannot retrieve two conflicting versions without observable context. Drift must not silently retire the old obligation. [Handover/version contract](HANDOVER.md).

![Offline opportunity filters](figures/opportunity_filters.png)

## Architectural and publication assessment

Keep matching as the working allocator, A-GEM provisional and SGD as reference. The current historical baseline protects an inactive task only in its recorded owner; it does **not** protect every task in every expert. A comparison against uniform protection alone would test a weaker baseline and would not establish the value of transfer.

Before a future transfer study, the architecture needs an explicit capability/uncertainty ledger, an equal-budget assessment partition, version-consistent evidence, a retrievability contract and coordinated establish-before-release transitions. These are design requirements, **not changes implemented in Stage 4A**. The current fixed server can remain a deliberate constraint; if it blocks transfer, report that failure rather than silently replacing it.

The [targeted literature review](LITERATURE.md) covers fifteen central methods, including PRISM, SAME, SEED, CP-MoE, GRAPA, HAT, R²MoE, consolidation and interference-aware routing. Expert-specific protection, role separation and redundancy-based capacity reclamation already have substantial prior art. The full ECCV method and GRAPA comparison remain incomplete. The precise proposed contract is not established as novel, and the evidence does not validate a superior algorithm. This package supports a transparent feasibility/mathematical technical report.

## Decision and stopping boundary

A large Stage 4B on this benchmark would almost never activate the proposed mechanism. **Do not run it.** The [conditional protocol](STAGE4B_CONDITIONAL_PROTOCOL.md) defines historical, uniform, fixed-verified, dynamic-verified and SGD controls, shared establishment, thresholds, timing, resource ceilings, fresh-environment planning, endpoints and failure gates. It remains a proposal awaiting approval, with the present feasibility gate failed.

If you wish to continue later, first authorize a narrowly scoped **design-only** review of whether an independently motivated reusable-capability task and observable version contract can supply genuine opportunities under the fixed budget. It must preserve this negative result and cannot choose a benchmark for a favorable algorithm ranking. Active backup development/migration is a separate mechanism with consolidation prior art and explicit costs; it has not been authorized or attempted. No new router, copying, distillation, sweep, reset or world-model/control work began.

Stage 4A is finished. Stage 4B and all new mechanism work remain stopped pending your approval. See the [completion checklist](README.md) and [reproduction instructions](REPRODUCE.md).
