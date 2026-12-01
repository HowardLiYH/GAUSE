# Stage 6A: bounded offline diagnosis

Status: diagnostic plan fixed before reading the new gradient outcomes. This stage authorizes read-only reconstruction, mathematical projection calculations and design documents. It does not authorize training a GEM learner, continuing saved trajectories, or implementing a router/shared expert.

## Observations and sample

Use all 96 Stage 5C calibration trajectories for balanced/nonempty × SGD/A-GEM × 12 environments × 2 initializations. Do not select environments by retention failure. Use all 119 usable ten-step checkpoints per trajectory (after updates 10 through 1190), diagnosing the next already-recorded update. Total 11,424 state/update observations. The terminal 1200 checkpoint has no subsequent recorded update and is excluded. Unrestricted allocation is outside this focused diagnosis.

The primary descriptive window is after the first A1 acquisition and before its first recurrence: zero-based next-update indices 500–899, or 40 saved states per trajectory. Also report every other phase and every previously observed inactive capability. Do not treat checkpoints as independent experimental units. Average initializations within each of the twelve environments, then show environment distributions and descriptive t intervals; no confirmatory causal test or retrospective Stage 5C reclassification is made.

At each state, restore a private copy of evidence/history metadata, observe the already-recorded current context, and read the recorded winner. Reconstruct the existing replay selection using its saved state, seed and next-update index. Regenerate only the exact deterministic minibatch that supplied that already-recorded update, and the same 2048-example evaluation probes used in Stage 5C. Record exact sample IDs; check sampled A-GEM IDs, version pointers, protection obligations, gradient/direction norms and losses against the saved trace. No step method is invoked, no replay insertion occurs, and no derived parameters become a later state.

The saved states do not contain all nine intervening weight states between checkpoints. Their exact per-step gradients and finite-step effects are unavailable without replaying training; do not reconstruct them. Full traces still permit membership, update-recipient and replay-count accounting on all 1200 original steps.

## Diagnostics and fair mathematical comparison

For each selected expert, compute the ordinary gradient g and the individual mean gradients H_s for the SAME replay samples selected by the inherited sampler. Their sample-count-weighted sum must reproduce the concatenated aggregate gradient. For SGD states, this replay selection is hypothetical diagnostic information; distinguish it from actual SGD, which reads no replay.

Reconstruct the recorded actual direction (SGD or aggregate A-GEM), then apply the inherited norm-10 global clipping for the one-step diagnostic. Compare each eligible sampled gradient with g, the aggregate-projected direction and the mathematical individual-constraint projection. The latter is an offline vector calculation only: it is not connected to a learner or used to generate a trajectory.

Use the independent probe gradient for each previously observed inactive capability only to assess local distribution mismatch. Evaluate the effect of the **already-recorded actual update** using a temporary parameter expression theta−.03*v and fixed probes. This is a finite-step diagnostic at one saved state, not a new training run. Also evaluate the same selected replay sample's finite loss change. No GEM rollout or GEM finite-step performance claim is made.

Classify and report overlapping mechanisms rather than forcing one exclusive cause:

1. Protection membership: acquired/historical recipient, selected expert, eligibility, agreement with evaluator-best expert, and population loss consequence. A different best expert does not automatically mean the historical proxy is incorrect.
2. Replay representation: eligible capability absent/present, count and fraction of aggregate samples, version consistency, age and distinct source-minibatch count. Seven stored observations are not seven independent batches.
3. Aggregate cancellation: an individual sampled constraint is violated while the aggregate constraint is satisfied. Report counts and conditional denominators; distinguish ordinary g from projected direction.
4. Residual interference: sampled compatibility with evaluator-gradient conflict; sampled first-order compatibility with sampled finite-step damage; evaluator first-order compatibility with evaluator finite-step damage. These respectively suggest sample mismatch or curvature/local approximation, without identifying the unique cause of cumulative forgetting.

All gradient-sign tests use normalized rows and a tolerance 1e-10 × max(1, direction norm). Retain exact-zero and near-zero rows explicitly. Finite-loss classification uses 1e-10 × max(1, baseline loss); preserve raw differences so the numerical threshold cannot conceal effect size. A direction is near-zero at norm ≤1e-10 × max(1, current-gradient norm). These are numerical diagnostics, not protection-performance thresholds.

## Numerical projection and limits

The diagnostic QP is min 0.5||v−g||² subject to H_s v≥0, at most four constraints and 224 coordinates. Enumerate active subsets deterministically, normalize nonzero rows, solve active Gram systems with a declared SVD cutoff, and check primal feasibility, nonnegative dual multipliers, stationarity and complementarity. Exact-zero constraints impose no restriction; nonzero near-zero gradients remain normalized constraints. No ridge/denominator epsilon, softened feasibility, dual-margin bias or arbitrary score is introduced. Reject a failed KKT certificate; do not silently fall back to zero.

Compare geometric feasibility, projection distance, retained gradient energy, current descent, active constraints and zero/near-zero directions. Geometric repair is not evidence of useful retained prediction or a deployable policy. A-GEM and individual projection see identical historical sample IDs at the same state; differing calculation/solver costs are counted.

## Resource and decision boundary

One CPU worker, one numerical thread, 7200 CPU-second ceiling including tests, profile, offline diagnostics, failures, analysis and verification. A 180-second routine-work allowance covers reading/editing/provenance/publication. Profile on existing Stage 5C preflight checkpoints before the 96-trajectory offline analysis; reserve 1200 CPU-seconds and use a twofold per-trajectory cost estimate. Stop if this exceeds the ceiling.

Judge GEM motivation from cross-environment prevalence, independent-gradient corroboration, remaining descent and alternative failures, without claiming cancellation is already the principal cause. A conditional Stage 6B protocol may be prepared for review; no implementation or training follows automatically. Stage 7A modular architecture is the next major milestone and does not depend on Stage 6B succeeding. No additional protection sweep is authorized.
