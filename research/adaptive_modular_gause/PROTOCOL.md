# Stage 2 prereport protocol

## Status and authority

This specification implements the bounded work authorized in [USER_RESEARCH_PLAN.md](USER_RESEARCH_PLAN.md), with the explicit clarifications in [DESIGN_REVIEW.md](DESIGN_REVIEW.md). The operational lock is [configs/protocol_lock.json](configs/protocol_lock.json), created only after tests and development preflight pass. Its timestamp and reporting-start timestamp establish ordering. This text is a prereport specification, not a retrospective claim of preregistration with an external registry.

## Fixed factorial and benchmark

Systems: original V4-derived neural GAUSE (`original`), the existing quality gate (`gated`), adaptive balanced `matching`, and genuinely shared `monolith`. Update rules: `sgd`, `replay`, `agem`. This yields 12 arms. No additional learner, allocator or protection mechanism is tested.

Reuse `research/neural_pilot/core.py` for the generator, model, gradient, initialization, causal EMA server and matching objective; reuse `research/quality_gate/core.py` for its locked configuration and score/gate. Historical reference: commit `414b6dd330ba88cf34ea287bce260d07f66ba69c`. Imported files are hash locked and remain unmodified.

Four observed task labels A/B/C/D; eight Gaussian features plus four task-label inputs; two hidden families with the inherited nonlinear targets and observation noise `.1`. Two width-16 homogeneous tanh experts have 448 total parameters; the width-32 monolith also has 448. No output bias, task-indexed parameter table, extra trained router or frozen backbone is added. Current and independent quality batches each have 16 examples. Learning rate `.1`; global gradient norm limit `10`; EMA rate `.2`; quality loss scale `1.01`; inherited EG rate; GAUSE lambda `1.5`; matching switch cost `.03`; gate delta `.05`.

Schedule: A B C D A B C D A, 100 updates/visit, 900 total. Conditions: unchanged A; A projection drift at its first return, with the inherited changed target used on all subsequent A observations. Other tasks do not change. Exogenous inputs, noise and random decision tapes are paired across conditions. Neither condition nor future schedule, family, evaluator probes or future targets is passed to the learner step.

## Environment selection and initialization

Development environments: previously inspected seeds 14001, 14002, 14004, initialization 4401. Profile uses 14001 unchanged once; development preflight uses all three environments in both conditions (72 trajectories), with no performance tuning.

Reporting selection: inspect ascending seeds 26001–26100 and accept the first two in each unlabeled grouping 0011 (AB/CD), 0101 (AC/BD), 0110 (AD/BC). Generator metadata alone determines acceptance. [Seed audit](configs/seed_audit.json) records prior JSON/JSONL seed values; [reporting configuration](configs/reporting.json) includes every inspected seed. Initializations 6401 and 6402 are paired within each environment. Six environments × two initializations × two conditions × 12 arms = **288** trajectories. No reporting model is fitted before locking.

Train population persistent identity 0 for the first 100 A updates using ordinary SGD and the original affinity update. Copy the entire compatible state, prefix trace/events and memory into all nine population arms. The monolith gets its own 100-update prefix and copies it into its three arms. Random tapes are shared by cell and indexed by absolute round. Matching begins with `[0,1,0,1]`, inherited from the controlled-prefix studies, never the hidden family map. There is no optimizer momentum; parameters and all causal bookkeeping constitute optimizer/learning state. Verify exact prefix identity within each compatible group. Primary interpretation is conditional on controlled A acquisition.

## Causal timing and memory

1. Observe current task/input. If the task changed, finalize the previous visit's protection recipient using its final 50 actual recipients, ties resolved by the most recent tied identity. The current visit has no finalized recipient until the next observed transition. No future boundary is consulted.
2. Choose the prediction server from the **old** task-loss EMA and persistent-identity tie tape, before current labels. Score that server's pre-update predictions once labels arrive.
3. Compute all current losses. Allocation may use those current labels. Matching uses the inherited updated EMA and switch-cost objective; GAUSE/gate use the inherited score and tie rules.
4. For selected expert i, eligible memory consists of previously observed inactive tasks whose finalized recipient equals i. The monolith owns all its observed inactive tasks by the same rule. Matching ownership, prediction serving and historical protection remain distinct.
5. Draw up to 16 historical training examples. Sort eligible tasks by exogenous task-order keys; shuffle each task's occupied FIFO indices by independent priority keys. Take one example per task in round-robin order, skip exhausted buffers, never replace. This balances task counts within one when all buffers have enough samples. Identical state and keys give identical replay/A-GEM samples. Task IDs break exact-key ties.
6. Compute one update direction, globally clip it and commit exactly once. Compute independent post-update quality; apply the historical EG affinity update only where the original contract does so. Update EMA, recipient counters and history.
7. Insert the current 16 **training** examples and observed labels into that task's FIFO, retaining its last 32 examples. No quality-assessment or evaluation example enters replay. The active task is excluded from history; changed A memory refreshes naturally over its next two observed minibatches. There is no drift-triggered reset.

All systems allocate the same FIFO and metadata allowance, including SGD; SGD does not use it for learning. No eligible history makes all update rules exactly SGD.

## Directions and numerical rules

Let g be the current mean-MSE gradient, m the sampled historical mean-MSE gradient. SGD uses g. Replay uses `.5*g + .5*m` when history exists, g otherwise; a nonempty sample with exactly zero m still halves g. A-GEM uses g unless `g·m < 0`; on conflict use `g - (g·m)/(m·m)*m`. Compute via a normalized memory vector to avoid squaring a tiny norm. Exactly zero m leaves g unchanged; norms below `1e-12` are flagged, not discarded. No epsilon modifies the projection denominator. Global clipping is last and preserves the halfspace up to roundoff. Mathematical checks use relative/absolute tolerances `1e-10` appropriate to float64. Record preclip energy ratio; when g is zero, store zero with an invalid-energy flag rather than divide by zero.

Only the selected learner changes. ER and A-GEM do not perform separate current and history commits. Post-update quality and later affinity changes are part of the treatment, not frozen to the SGD trajectory.

## Observers and outputs

Data pools remain separate: current training, stored training replay, independent current quality assessment, independent noiseless diagnostic probes (32/target), and noisy final evaluation probes (256/target). Both original and changed A targets are retained for observers. Causal policies receive none of the observer data.

All 900 rounds record served MSE, recipient/server, quality, gradient/direction norms, clipping, current before/after loss, alignment, eligibility, sampled historical IDs/tasks, projection/conflict statistics when computed, affinity/EMA, ownership/protection maps and resource counters. Independent before/after and unrestricted-SGD shadow probes run at the fixed schedule in the design review; no shadow parameter change is committed. Freeze the pre-update diagnostic server for before/after comparisons. Store task-average expert losses, population minima, served changes and recipient changes. Store continuous redundancy gaps without declaring a capability threshold.

Evaluation checkpoints occur at 0, 1, 5, 20, 50 and 100 updates in each visit, 54 events/trajectory. They include all model parameters, task-average losses, original/changed A probes, server identities, observed maps and task-gradient cosines. Full final state, replay buffer, trace and events are compressed into `checkpoint.npz`; both prefix checkpoints and random tapes are stored per cell. Model checkpoints permit exact continuation with matching identity and exogenous tape.

## Metrics and interpretation

Primary: mean pre-update served MSE at zero-indexed rounds 100–899. Also report total 900-round and post-prefix cumulative MSE, B/C/D acquisition (100–399), unchanged returns, changed-A learning, per-task error, final macro error and checkpoint recovery. Distinguish old-A forgetting from error on the changed A relationship.

Six protected endpoints: served and best task-average expert error for (1) original A after B, (2) zero-shot returns of unchanged tasks, (3) dormant B/C/D after the first A return. Endpoint means are averaged across two initializations within each environment before guarding. A candidate must not worsen **any endpoint in any environment** by more than `max(.01, .10*reference_error)`.

Best capability is the minimum of expert **task-average** losses, never a per-example oracle. Serving gap equals served task-average loss minus that capability. Offline family grouping uses final-50 recipient majorities for each most recent visit at acquisition and final checkpoints; hidden families only score it. Correct grouping does not imply retention.

## Locked statistical analysis

Independent unit: environment (n=6); average its two initializations before inference. Conditions remain separate. Report all six effects and their three two-environment strata. For every planned contrast compute `(candidate_MSE-reference_MSE)/reference_MSE` per environment, its arithmetic mean, two-sided paired Student-t 95% interval (df=5), and two-sided p value. These small-sample intervals are approximate descriptive screening summaries; environments are balanced by construction. Do not count trajectories, checkpoints, tasks or initializations as independent replications.

One 54-comparison primary family: within each system, replay versus SGD, A-GEM versus SGD, A-GEM versus replay (12/condition); within each rule, original versus matching, gated versus matching, original versus monolith, gated versus monolith, matching versus monolith (15/condition). Apply Holm correction jointly across both conditions. Unadjusted intervals are labeled as such; Holm-adjusted p values determine the statistical success gate.

Eight secondary interactions: for each condition, original/gated × replay/A-GEM, calculate `(system_protected - system_SGD) - (matching_protected - matching_SGD)` in **absolute MSE**, paired by environment. Apply Holm within this eight-comparison family. A favorable interaction is not an overall advantage over matching.

Strong prediction benefit requires all: mean paired relative improvement at least 10%; 95% interval strictly favors the candidate; Holm p < .05; at least four of six environments improve; each pairing-stratum mean improves; all six per-environment retention guards pass. No retention-led success alternative is enabled. Descriptive retention gains remain reportable. Nonsignificance is not equivalence. Ranking/selecting the lowest observed arm does not constitute a confirmatory comparison of post-hoc winners.

## Budget, execution and failure policy

Local CPU only, at most two workers, one numerical-library thread each. Ceiling 7,200 CPU-seconds including tests, profiling, development preflight, reporting, failed experimental attempts, worker observers and verification. The ledger records dispatch reservations before jobs begin. Unknown interruption retains its full reservation. A per-worker CPU timer stops a cell approaching its reserved budget; unmeasured failures remain conservatively charged. No paid services or GPU work.

Profile one full cell with a 180 CPU-second reservation. Bound subsequent cell reservations by four times the worst measured development cell (minimum 20 for preflight and 10 for reporting), rounded upward. Require projected reporting cost plus incurred charges and 120 seconds verification/coordinator headroom below the ceiling. Observers have a fixed bounded schedule; if projection fails, revise observer overhead openly before reporting or stop. Never reduce guards or change environments to obtain a win.

Counts distinguish conceptual commits from physical reuse of two prefixes: 900 per arm, 9,800 unique commits/cell rather than 10,800. Every arm has 14,400 current gradient examples; protected methods add up to 12,800 historical examples. Count learner-example forwards, backwards, memory reads and observer operations separately. Persistent numeric bytes include model, FIFO, affinity/EMA, histories and counters; exogenous tapes/observer traces are reported separately. Temporary gradient storage is bounded by five parameter vectors plus a conservative 64 KiB learner-step numeric workspace; Python/library/runtime overhead is captured only by process RSS. RSS is the worker high-water mark, not an incremental per-arm allocation. CPU measurements include serialization/observers; algorithm-only speed is not claimed. This is **not a compute-matched experiment**.

## Completion and stopping

Required before reporting: tests pass, development finite/resource/causality checks pass, baseline parity verified, projection tests pass, conflict/eligibility reported, budget passes, source/protocol/configuration locks written. Required after reporting: all 288 artifacts verified, paired analysis and figures produced, historical files preserved, complete report and manifest, documentation checklist updated, GitHub main publication verified. Then stop. No Stage 3 or control/world-model experiments are authorized by this protocol.
