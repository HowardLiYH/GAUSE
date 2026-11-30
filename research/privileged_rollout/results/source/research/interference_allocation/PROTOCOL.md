# Locked prospective population-allocation study

This is one bounded M2 continuation following commit `a8f4a1d2c38745b6b438d381f21f837fd8c3e2ae`. Literature review and mathematical formulation precede implementation. The broad mechanism has close prior art; no novelty or GAUSE-affinity validation is assumed.

## Arms and fixed settings

Four arms: `matching` (inherited adaptive matching), `memory_matching` (matching with refreshed buffer compatibility), `gain` (argmax G), and `utility` (argmax G−D). D is the **sum** of positive inactive-task population capability increases. Coefficient one, no tuning or additional gates. Both preview arms compute exactly the same two candidate gradients and before/after assessments. Only their selection objective differs. Exactly one update is committed even when both utilities are negative.

Use the inherited two homogeneous width-16 tanh learners (448 float64 parameters); learning rate .1; gradient norm clip 10; gradient batch 16; independent assessment batch 16; serving EMA rate .2; matching switch cost .03; loss scale 1.01; nine 100-round blocks A/B/C/D/A/B/C/D/A; unchanged generator and changed-A rotation at round 400. Only the generator/observer sees the change flag. Allocation receives current labeled batches and previously observed state, never future data, hidden families, frozen probes or drift metadata.

Common A training forces persistent identity 0 for 100 updates using inherited SGD, causal serving and EG bookkeeping. Matching's initial declared map is (0,1,0,1), independent of family metadata. Branch before B with byte-identical complete state, FIFO memory, compatibility initialization, trace history and serving/allocation random tapes. After branching affinities remain stored and unchanged in all four arms, with no influence on selection. These are **conditional comparisons following controlled A acquisition**, not unrestricted architecture comparisons from initialization.

## Observation order, memory and matching

At each round:

1. Select the prediction server from the old common serving EMA; score its prediction on the arriving 16-example gradient batch before any target-dependent allocation. The current training targets then become available to all arms.
2. Reveal the independent 16-example assessment batch already generated as `qz/qy` in the earlier framework. This consumes 16 observed labeled examples per round, separate from the 16 gradient examples, and changes their timing from post-selection to pre-selection. No additional stream batch beyond those two is generated for practical allocation. All arms have the same permitted access: 28,800 observed examples per 900-round trajectory, of which 14,400 are gradient examples and 14,400 assessment examples.
3. Freeze the prior FIFO contents. Current-task assessment uses only the fresh batch, replacing rather than mixing stale current-task FIFO examples. Each previously seen inactive task uses its FIFO assessment examples. Unseen tasks are excluded from G/D, and partially filled buffers use all available examples without padding. Each memory is shared across learners within an arm, not a separate 32 slots per learner.
4. Evaluate candidates when required, choose a recipient, and commit only its update. Reuse the selected candidate's already computed parameters. Rejected candidates cannot modify real model state, memory, compatibility, RNG or history.
5. Update the common serving EMA using the pre-update gradient-batch losses, with exactly the inherited formula. Extra allocation-compatibility estimates never enter this EMA. Retain the inherited independent post-update quality measurement (on the same assessment batch) for recorded diagnostics/common-prefix EG only.
6. Append **only that round's assessment examples** to the current task's FIFO, after the choice/update. Keep the newest 32 in observed order; no gradient-training examples or evaluator probes enter memory. Store observation timestamps. After drift, A's old entries are replaced after two A rounds; no buffer reset or privileged boundary signal is used. At first encounter the buffer becomes 16 then 32 examples. No FIFO entry ever provides a replay gradient.

`matching` uses the inherited updated common EMA for its balanced assignment and otherwise ignores memory. `memory_matching` computes a separate 2×4 compatibility matrix each round: current column is pre-update loss on the fresh assessment batch; inactive observed columns are reevaluated on their FIFOs; unobserved columns are the constant 1.01 prior. It applies the exact existing balanced matching objective and .03 map-switch cost, with no extra EMA/smoothing. The matrix is allocator state only. This comparator tests whether refreshed competence/memory suffices without prospective updates.

Preview candidates use the gradient batch only. G/D use min-over-learners of **task-averaged** assessment loss, not the average of per-example minima. Stable seeded identity ties are unchanged. For the gain-only arm D is computed but ignored in selection, ensuring equal preview computations and assessment access.

## Fresh data and locks

Scan seeds 16001..16100 ascending using generator family metadata only, accepting the first two per canonical grouping 0011/0101/0110. Use initializations 4601/4602 and both conditions: 6×2×2×4=96 reporting trajectories, 24 four-arm cells. Publish the full inspected-seed log; no outcome-based selection. Common-prefix reuse gives 79,200 unique actual reporting learning updates versus 86,400 conceptual trajectory updates.

Preflight uses separate environment 17001, initialization 4701, both conditions, all four arms: eight complete development trajectories and two shared prefixes. It is a technical/readiness check, not a tuning set. Freeze protocol and scientific sources before this preflight; source changes after it require archiving invalid attempts and relocking before any reporting. Do not change the objective or hyperparameters on the basis of preflight outcomes.

## Preflight pass/fail before reporting

Require all unit checks (candidate fidelity, baseline fidelity, causality, disjoint streams, FIFO timing/drift refresh, inactive-task handling, population-min operation, sum/positive-part utility, forced negative-utility update, tie/permutation invariance, no candidate/RNG side effects, shared prefixes, observer noninterference, exact resume and counters) to pass.

Require eight complete finite preflight records; exact candidate-commit/reference agreement within 1e-12; at least 100 post-prefix candidate decisions with inactive tasks; nonconstant estimated and independent-reference damage and gain values so correlations/errors are defined; and data for both harmful and nonharmful candidate updates using the fixed 1e-8 diagnostic threshold. The sign, magnitude and accuracy of correlations are scientific outcomes, not tuned pass criteria. Low agreement is reported and does not permit improving the estimator before the fixed experiment. Stop if comparisons are technically undefined or implementation/resource checks fail.

Reserve four times the slowest measured preflight cell CPU for each reporting cell. Projection plus preflight must remain below 7,200 CPU-seconds. Use at most two worker processes and one numerical thread per worker. Ledger reservations are charged before dispatch and retained for interrupted work. A POSIX per-worker CPU limit enforces a conservative reserve for each cell; completed measured CPU replaces that reserve. No GPU/cloud jobs.

## Independent diagnostics and estimator validation

Use the existing independent noiseless 32-example diagnostic probes and 256-example noisy final evaluation probes. They are never read by allocation. Preserve 54 evaluation events with model weights, full 2×5 losses (old A and changed A separate), gradient cosines, current targets, serving choices, counts and assignments.

For every round, the observer evaluates before-update and both candidate-update populations on the independent 32-example diagnostic probes. Preview arms reuse their already computed candidate parameters; matching arms receive a discarded second candidate update for assessment only. Separate observer CPU/gradients/copies from native allocation. Turning the observer off must leave every actual learning state and loss identical.

Record estimated and independent-reference G, D, U for each preview candidate; per-task changes, inactive-task positive transfer, current best-learner identity, selected/rejected reference damage, and the privileged argmax reference-U choice at the same state. This privileged one-step choice is a diagnostic, not a trained baseline or deployable router. It permits separating noisy estimates from limitations of the objective. Reference probes are finite, not exact population expectations.

Report within each environment (initialization paired), by acquisition/unchanged return/changed A: Pearson and Spearman damage correlation, gain MAE/RMSE/bias, damage MAE, harmful-update precision/recall/balanced accuracy (D>1e-8; undefined denominators blank), frequency all U<0, exact/near utility ties, G-versus-U winner differences, conditional local damage reduction, reference-utility regret versus the privileged choice, and positive-transfer omitted by U. These event summaries are descriptive; rounds/candidates are not independent environment replications.

On utility-arm decisions where D changes the gain-only winner, compare both alternatives' independent reference damage and utility. Long-run retention effects are assessed by the complete utility-versus-gain trajectories, not attributed causally to selected favorable one-step examples. Record how often a candidate improves its own current-task assessment but gains zero population capability, and how often the utility winner differs from each same-state matching map. These diagnostics must not alter selection.

## Performance, resource and decision criteria

Primary served pre-update MSE: rounds 100–899. Secondary: full/cumulative MSE, B/C/D acquisition, unchanged returns, changed A recovery, grouping, per-task switches, competence matrices, served/offline-best/serving-gap decomposition and local positive/negative transfer.

Protect the same six endpoints as the previous study: served and best-available original A immediately after B; unchanged-target zero-shot return; dormant B/C/D after first returning A. A's new target initial loss is not forgetting the old target. Grouping after drift is only a coarse compatibility indicator.

Average initializations inside each of six environments. Relative primary harm is (candidate−comparator)/comparator per environment, then average. A benefit requires ≤−10% mean harm, 95% paired t interval (df=5) below zero, improvement in ≥4/6 environments and all three grouping means, **in both return conditions**. Retention protection requires no protected endpoint in any environment worsening by more than max(.01,10% comparator). Report the previous 64-resample stratified sensitivity intervals without substituting them for the locked t decision. Keep +5% prediction noninferiority (one-sided 95% bound) and ±5% equivalence (two-sided 90%) separate. Wide intervals remain inconclusive; no multiplicity-adjusted confirmatory claim.

Primary utility comparisons are against matching, memory_matching and gain. A meaningful general success requires benefit plus protection against all three, in both conditions. Gains only versus historical GAUSE do not suffice. If retention improves but primary prediction fails, describe the trade-off without changing criteria. “Reasonable cost” has no after-the-fact binary threshold: report measured native time, arithmetic counts and memory alongside results, rather than declaring efficiency superiority.

Track native learner-example forwards/calls, gradients/examples, parameter-copy counts/bytes, assessment and memory reads, committed updates, matched observation access, peak resident memory, persistent memory, native allocation CPU and observer CPU. Matching computes one native gradient per round; each preview arm computes two after the prefix. All commit one. Extra diagnostics are not free, but not part of a practical baseline's intrinsic allocation cost. Arithmetic proxies use the inherited width/input dimensions and exclude activation/array-operation costs; they are not hardware FLOP benchmarks.

## Stop

Preserve all earlier files and outcomes. Deliver literature/novelty limits, math, this protocol/lock, implementation/tests, preflight, full raw/aggregate results, estimation accuracy, figures, resource trade-offs and recommendation. Stop after the bounded study. No broader sweeps, estimator tuning, affinity addition, downstream application or GAUSE v5 release is authorized.

## Technical relock before reporting

The first preflight stopped at the completeness assertion: the inherited, unused `scores` trace field was initialized to NaN and never populated. Both completed matching trajectories had zero candidate-commit error. No reporting run started. Remove the obsolete field rather than fabricate a score or relax completeness checks; add a full-trace finite regression test. Archive the original lock, source snapshot, tests, failed log, checkpoints and ledger in `results/invalid_attempt_01/`. The experimental algorithms, environments, hyperparameters and decision criteria do not change. Conservatively charge the full unresolved 360 CPU-second reservation to the replacement preflight and final cumulative budget.

The replacement preflight completed eight trajectories in 10.189827000 CPU-seconds but its assessment JSON failed to serialize NumPy Boolean checks. Archive this complete preflight and its source lock in `results/invalid_attempt_02/`; convert the checks to built-in Booleans and add a serialization regression test. Relock and repeat the same technical preflight without changing allocation, estimation, seeds or criteria. Carry 370.189827000 seconds into the final budget (360 reserved for attempt 01 plus measured attempt 02). These technical repeats are fully disclosed; they provide no tuning choices.
