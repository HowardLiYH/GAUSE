# Stage 4A offline analysis plan

This plan precedes the new calculations. The [directive](USER_STAGE4A_DIRECTIVE.md) authorizes offline inspection, mathematics, literature review and a conditional proposal, not training or handover experiments. The reference is `5e44e0cdca8c05fa0668b2599c76796ad0a8b6e6`. No historical file is edited except the root README, whose exact previous bytes are archived.

## Scientific distinctions

The current historical-recipient A-GEM baseline protects an inactive task only in its recorded historical owner. It does **not** protect every task in every expert. Uniform protection is a distinct proposed baseline. Reassignment may release the present owner or repair an incompetent owner; these are different events. Neither changing a label nor projecting a gradient creates capability.

The existing events contain full model parameters at updates 0,1,5,20,50,100 of each visit. We can evaluate these fixed snapshots and reconstruct historical buffers directly from the deterministic saved stream. We must not replay optimization to fill missing intermediate states. Duplicate visit-boundary snapshots are deduplicated by time, preferring the next visit's update-0 record. All current-feedback calculations use the actual next recorded minibatch at t, after the saved model state at t, and before its committed update; t=900 has no next update and is excluded from gradient opportunities.

## Capability analysis

Read all 216 population Stage 2 trajectories (three allocators × three updates × six environments × two initializations × two conditions) and all 480 Stage 3 trajectories. Monoliths have no recipient alternative and are excluded, not counted as transfer failures. Preserve the exact earlier Stage 2 19,872-row/143-close-row calculation as a legacy reproduction, but use deduplicated snapshots for new temporal summaries.

The principal working-reference subset is matching with SGD/A-GEM: 48 Stage 2 and 96 Stage 3 trajectories. Stage 2's six and Stage 3's twelve independent environments remain separate, as do updates and conditions. Other arms provide descriptive context. No checkpoint, task, initialization or arm is treated as another independent environment.

For each already observed capability, use existing independent task-average probe loss. At each c in {.25,.50,.75}, adequacy means loss <= c × zero-predictor probe MSE. Similarity means expert-loss gap <=.05 × that same baseline, independent of adequacy. Report both adequate with similar/unequal errors, exactly one adequate, and neither adequate (split similar/unequal). Also report owner competence, alternate competence, served competence, and retained-but-unretrieved cases. Alternative acceptability is reported under absolute adequacy, relative deterioration <=max(.01,.10×incumbent loss), and their conjunction; relative tolerance is a diagnostic sensitivity, not retroactively validated policy calibration.

Include original A and, after observed changed-A data, the new A target as distinct **evaluator-defined** capabilities. Do not feed these version labels into a causal manager. Report old-A separately after drift: the existing four FIFO slots and task-label EMA cannot identify or retrieve two versions of A. Current-target aggregates must not silently stand in for old-version retention.

Redundancy duration means consecutive sampled adequate snapshots, with elapsed observed span and sampling gaps, not a certified continuous duration. Report isolated occurrences, right/left censoring and episodes by run/environment. Repeat the calculation for current-target, inactive capabilities; no target-conditioned choice is deployed.

## Causal assessment feasibility

Reconstruct only quality-assessment examples with observation time strictly <t. No evaluator data is passed into causal estimates. Test separate FIFO assessment sizes 8,16,24 per task. These correspond to hypothetical equal-budget splits of the 32 examples/task into (24 training,8 assessment), (16,16), and (8,24), not extra free memory. The archived models were actually trained with 32 training examples/task: evaluating their snapshots with a proposed buffer does not identify the effect of changing that training allowance.

For each task label, retain the first 64 observed quality targets' squared-value sum and count as a frozen causal zero-predictor reference (use fewer only until 64 are available). For every assessment size, compute expert losses on its past-quality FIFO and compare the same three normalized thresholds with the independent evaluator classification. Also report same-threshold comparisons using the causal baseline to separate scale-estimation from loss-estimation errors. Report false-positive/false-negative substitute declarations, sample counts, data age, repeated buffer use and version contamination. No binomial certificate is claimed for adaptively selected models or repeated finite-buffer queries.

## Learning freedom and actionable opportunities

For matching SGD/A-GEM snapshots at 100<=t<900, reconstruct the actual current gradient and each eligible historical gradient from causally observed training data. Use original replay priorities/order and the actual recorded winner. Verify reconstructed norms/dots/projections against saved traces where present, with numerical tolerance. No parameter subtraction or optimization trajectory is permitted in this offline implementation.

For each incumbent obligation on the current recipient, remove just that task from the historical sampling set, recompute the A-GEM aggregate using the inherited task-balanced sampler, and compare clipped directions. Report (a) individual-task gradient conflict, (b) aggregate projection cost, (c) change in current first-order descent g·v normalized by ||g||², (d) harm to every remaining sampled task gradient, and (e) possible added restriction for the receiving expert on its current-task hypothetical gradient. Adding an obligation to the receiver can impose a bottleneck; no learning allocation is changed.

Use the complete 32-example training FIFO to reproduce historical reference calculations; additionally report the main 16-training/16-assessment split as a same-state sensitivity. Neither recomputation proves the corresponding future training trajectory would be beneficial. An aggregate-gradient halfspace need not be nested after removal. Empty protection gives unconstrained SGD; near-zero gradients follow the inherited implementation exactly.

Define a descriptive opportunity funnel, at every threshold: incumbent and alternate independently adequate; alternate within the relative deterioration tolerance; current winner is the incumbent and is learning a different task; removal improves normalized first-order descent by at least .01; and the unchanged EMA server uniquely selects the receiver. A tied EMA is not reliable retrieval. Separate potential release from owner-repair, and distinguish evaluator-qualified opportunity from causal-buffer verification. The .01 value is a fixed diagnostic scale, not a proven practical loss threshold. Also record whether an incumbent is required to learn another task within the next 100 recorded steps; that future-looking label is diagnostic only.

## Resources, inference and decision

CPU-first, at most two workers and one numerical thread each, 7,200 CPU-seconds including tests/failed attempts. Reserve and record each offline job. No new neural training tests. Tests use mathematical vectors and saved snapshots; assertions prohibit parameter mutation. Preserve raw tables, source hashes, errors, and all prior-file hashes. Any correction after running is documented; Stage 4A is retrospective diagnosis, not a confirmatory trial.

Report environment-level counts/rates and observed spans, not p values over thousands of checkpoints. Do not pick thresholds or a favorable subset to increase opportunity counts. A large Stage 4B is not justified unless opportunities survive competence, meaningful constraint relief, causal verification and unchanged-router retrieval across environments. Prepare a conditional bounded protocol with fixed/dynamic arms differing only in whether existing responsibilities move, but do not run it. Stop for the user's approval after the independent recommendation.
