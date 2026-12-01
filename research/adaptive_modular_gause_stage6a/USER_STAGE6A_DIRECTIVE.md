# Adaptive Modular GAUSE — Stage 6A: Capability-Specific Knowledge Protection

I have reviewed the completed Stage 5C investigation at commit `ca57925f81a889651db2c3d71b4bc889e4eaf4c6`.

I agree with retaining balanced matching as the working reference and nonempty matching as a promising experimental comparator.

The Stage 5C result is particularly encouraging because nonempty matching establishes substantial, consistent prediction benefits in the calibration benchmark. Its remaining limitation is a specific retained-capability failure, principally A1 before recurrence.

I would like to investigate this limitation directly before advancing to our planned fine-grained and shared-expert architectures.

## 1. Preserve the existing findings

Preserve all prior implementations, artifacts, protocols, thresholds and conclusions.

In particular:

- Nonempty matching improves calibration prediction by 14.63% with SGD and 19.49% with A-GEM.
- Prediction improves in all twelve calibration environments under both update rules.
- The complete prediction-and-retention criterion fails.
- Nonempty matching predominantly discovers the ABC/D parent grouping.
- A1 acquisition improves, but A1 is forgotten more severely before recurrence.
- Both population-best and served A1 retention fail.
- Changing only the prediction router cannot repair the population-best failure.
- The original balanced benchmark does not establish a reliable benefit from relaxed allocation.
- Neither balanced nor nonempty matching is established as universally optimal.

Do not reinterpret the completed study as validating a retention-safe allocator.

## 2. Scientific objective

Investigate whether capability-specific protection can preserve the prediction benefits of nonempty matching while reducing destructive interference on previously acquired capabilities.

Our immediate question is not another winner-selection or affinity problem.

It concerns the update performed inside the selected expert.

Specifically, determine whether aggregate historical-gradient protection conceals destructive interference on individual retained capabilities.

Do not assume that this is already established as the cause of A1 forgetting.

## 3. Diagnose the existing retention failure

Conduct a bounded read-only analysis using the saved Stage 5C trajectories, checkpoints, historical recipient records and causally available replay samples.

Focus on the period after initial A1 acquisition and before its first recurrence.

Include other capabilities and phases to avoid selectively examining only the most unfavorable endpoint.

Investigate:

A. Which expert acquired A1 and which expert subsequently carries its historical protection obligation.

B. Whether that expert receives updates on B, A0, C or D during A1's dormant period.

C. Whether A1 is eligible for protection during those updates.

D. Whether A1 actually contributes examples to the sampled aggregate memory gradient.

E. How many historical examples represent each protected capability.

F. Individual historical gradient norms and inner products with the ordinary current gradient.

G. Individual historical gradient inner products with the actual A-GEM-protected direction.

H. Cases where aggregate A-GEM compatibility holds while an individual capability's gradient indicates destructive interference.

I. Cases where sampled memory gradients indicate protection but independent evaluator gradients or finite-step loss changes reveal interference.

J. Whether the retained A1 evidence remains version-consistent.

K. Whether the historical protection-recipient proxy remains appropriate.

Distinguish at least four possible failure mechanisms:

1. Incorrect or missing protection membership.
2. Inadequate representation in sampled replay memory.
3. Cancellation of conflicts in an aggregate reference gradient.
4. Finite-step or distribution-level interference despite first-order sampled protection.

Use independent evaluator information only for retrospective diagnostics.

Do not introduce evaluator gradients, future task identities or probe losses into a deployable learning rule.

If some quantities cannot be reconstructed from saved states, report their unavailability. Do not regenerate entire training trajectories under this design-review authorization.

## 4. Primary protection candidate: capability-specific GEM

Review the original Gradient Episodic Memory paper:

https://arxiv.org/abs/1706.08840

And the Averaged GEM paper:

https://arxiv.org/abs/1812.00420

Our current A-GEM implementation constrains one aggregate historical memory gradient.

The proposed alternative uses separate sampled-memory gradients for each eligible historical capability.

Let:

g = current-task gradient.

g_s = historical gradient for protected capability s.

P_i = inactive historical capabilities protected by selected expert i.

Compute the protected direction v by solving:

minimize 0.5 ||v − g||²

subject to:

g_sᵀv ≥ 0 for every s in P_i.

Use the existing historical-recipient protection membership.

Do not simultaneously introduce capability-verified ownership, dynamic responsibility transfer or uniform protection.

Use the same sampled historical observations as the corresponding aggregate A-GEM implementation at identical states.

For A-GEM, combine their gradients using the inherited sample-count weighting.

For GEM, retain the separate capability gradients.

This isolates the effect of constraint aggregation as far as the intervention permits.

Document the precise mathematical differences from the original GEM implementation. Describe our method as a capability-indexed GEM-style adaptation rather than an exact reproduction if its sampling or solver differs.

## 5. Mathematical requirements

Derive:

- The primal projection problem.
- Its dual formulation.
- Karush–Kuhn–Tucker conditions.
- The relationship between the individual-constraint feasible set and the aggregate A-GEM half-space when the aggregate uses nonnegative weights.
- Conditions under which the two projections coincide.
- Counterexamples where A-GEM permits individual historical damage.
- Counterexamples where strict individual protection removes useful current-task descent directions.
- The finite-step limitations of gradient projection.

Verify that the zero vector always satisfies the homogeneous gradient constraints.

Do not claim that feasibility implies useful learning progress.

Because the benchmark contains at most four inactive capabilities, investigate a small deterministic quadratic-program solver or exact active-set enumeration.

Handle rank-deficient constraints, duplicate gradients, near-zero gradients and numerical tolerances explicitly.

Global clipping must preserve the intended half-space constraints.

Do not silently add a denominator epsilon or change feasibility to make the solver succeed.

## 6. Conditional future experiment

If the offline analysis provides a meaningful motivation for capability-specific protection, prepare a locked prospective protocol for the following factorial:

Allocators:

1. Balanced matching.
2. Nonempty matching.

Update rules:

1. Ordinary SGD.
2. Existing aggregate A-GEM.
3. Capability-specific GEM.

All six configurations must retain:

- EMA competence estimation.
- Existing causal prediction serving.
- Existing parent-workload ownership semantics.
- Existing version-indexed memory.
- Historical-recipient protection.
- Two independent width-16 tanh experts.
- 448 trainable parameters.
- One committed parameter update per round.

Use the exact existing versioned calibration benchmark.

Do not modify its generator, task sequence, observable context or target coefficients.

Preserve the actual Stage 5C calibration settings:

- Learning rate .03.
- Switching cost .1.
- EMA rate .2.
- Twelve visits of 100 updates.
- 14,336-byte packed evidence/state allowance.
- Seven replay examples per capability.
- Existing separate scoring/discovery/audit channels.

No audit or evaluator observations may become training memory.

No new examples are introduced.

The proposed reporting design is:

12 fresh independent environments × 2 initializations × 6 configurations = 144 trajectories.

This is a conditional protocol proposal, not immediate execution authorization.

## 7. Resource fairness

GEM must not receive more historical examples than aggregate A-GEM merely because it computes separate gradients.

For corresponding states, both methods should operate on the same historical-example selection.

Count:

- Current gradient examples.
- Historical gradient examples.
- Number of separate gradient calculations.
- Forward and backward computation.
- Solver operations.
- Temporary gradient matrices.
- Persistent model and evidence storage.
- CPU consumption.
- Observer computation.

Equal historical-example counts do not necessarily imply equal computation.

Do not claim a computational advantage without accounting for the quadratic-program solver.

Retain the two-CPU-hour ceiling and CPU-first workflow.

## 8. Evaluation

Retain the complete Stage 5C calibration endpoints, including every A0 and A1 intermediate and final guard.

In particular, preserve:

- Causal prediction MSE.
- First A1 acquisition.
- A1 before recurrence.
- A0 before both recurrences.
- B/C/D return and final performance.
- Population-best and served losses.
- Per-environment retention outcomes.

Add protection diagnostics:

- Individual constraint violation before projection.
- Individual constraint violation after projection.
- Number of active constraints.
- Aggregate cancellation frequency.
- Gradient energy retained.
- Current-task descent remaining.
- Zero or near-zero projected directions.
- Actual finite-step historical damage.
- Positive backward transfer.
- Replay representation by capability.

A smaller projection error or more satisfied constraints is not by itself evidence of useful continual learning.

## 9. Proposed decision criteria

The central scientific comparison is whether capability-specific protection repairs the retention weakness of nonempty allocation without erasing its prediction benefits.

Predefine comparisons that distinguish:

- Nonempty GEM versus nonempty A-GEM.
- Balanced GEM versus balanced A-GEM.
- Nonempty GEM versus balanced GEM.
- Nonempty GEM versus the established balanced A-GEM working reference.

Retain SGD controls.

Use independent environments as the statistical units, averaging initializations before inference.

Lock the comparison family, multiple-comparison adjustment, practical prediction margins and retention guards before fresh reporting.

Preserve the existing 10% prediction-benefit criterion and all protected-endpoint tolerances where applicable.

For the direct GEM-versus-A-GEM protection comparison, also propose a prospective retention-led criterion that requires meaningful A1 retention improvement, overall prediction noninferiority and protection of other capabilities.

Do not use that prospective criterion to reclassify earlier completed experiments.

Do not sacrifice A0, B, C or D merely to repair A1.

## 10. Alternative mechanisms

Review, but do not implement at this stage:

- Soft per-capability gradient constraints.
- Finite-step memory-loss protection.
- Capability-weighted constraints.
- Parameter-level protection.
- Functional Jacobian or gradient-subspace protection.

If the diagnostic analysis indicates that aggregate cancellation is not the main bottleneck, explain whether a different narrowly specified mechanism is better justified than GEM.

Do not combine several modifications into one unidentifiable algorithm.

Do not use another arbitrary weighted score.

## 11. Subsequent modular architecture direction

Our longer-term architecture investigation should now explicitly incorporate:

- Sparsely-Gated MoE.
- Switch Transformer.
- Mixtral.
- DeepSeekMoE.
- MoRAM.
- GRAPA.
- SAME.
- PRISM.
- HAT and related parameter-isolation methods.

We are particularly interested in fine-grained experts and shared experts under a fixed total parameter budget.

Potential later comparisons include:

- A width-32 shared monolith.
- Two independent width-16 experts.
- Four width-8 modules with two activated.
- One width-8 shared module and three width-8 routed modules.

These remain conceptual 448-parameter model designs before accounting for any additional learned routing parameters.

The next architecture study must address shared-module interference, compositional training, causal activation and protection of shared dependencies.

Do not assume a shared module constitutes independent redundant capability.

Do not implement these architectures during Stage 6A.

I would like the capability-specific protection investigation to inform this subsequent modular study, not indefinitely postpone it.

## 12. Authorization and stopping boundary

At this point, I authorize:

- Repository inspection.
- Targeted literature review.
- Mathematical analysis.
- Read-only checkpoint diagnostics.
- A detailed selective-protection design review.
- Preparation of the conditional 144-trajectory experimental protocol.

Do not start new neural training or implement a new learning policy until the diagnostic findings and final protocol have been reviewed.

Preserve all prior results.

Provide an independent recommendation on:

1. Whether individual-gradient cancellation is a meaningful observed failure mechanism.
2. Whether capability-specific GEM is justified.
3. Whether another narrowly defined protection method is better motivated.
4. Whether we should instead proceed directly to the fine-grained modular architecture study.

Publish the completed design and offline research package, update the README/checklist and stop.

Our objective is to preserve the demonstrated benefits of flexible allocation while developing effective knowledge protection, not to repeatedly modify mechanisms until they produce favorable results.