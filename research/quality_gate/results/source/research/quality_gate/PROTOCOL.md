# Locked quality-gated M2 experiment

This is one bounded four-arm study following commit `51f759a5b5db2d8ec6be2298b0ec9a08e83f0bfb`. All previous implementations and outputs remain unchanged. The [mathematical investigation](MATHEMATICS.md) and saved-state bonus/penalty decomposition precede the new implementation. Their counterfactual winners do not establish learning improvements.

## Arms and causal scope

Compare original V4-derived GAUSE, quality-gated GAUSE at fixed delta=.05, competence-only allocation, and adaptive balanced matching. Use the existing generator and two homogeneous width-16 tanh learners: 448 trainable float64 parameters; SGD learning rate .1, norm clipping 10; 16-example gradient and independent winner-quality batches; serving EMA rate .2; loss scale 1.01; lambda 1.5; EG eta 13/30; matching cost .03. No tuning is performed. Winner selection is the only changed GAUSE mechanism.

The quality gate solves max_i S_i subject to q_i≥max_j q_j−.05, where S_i=q_i+lambda alpha_(i,r)−lambda(max_s alpha_(i,s)−alpha_(i,r)). Eligible score ties use the existing seeded persistent-identity tie rule. Delta is in quality points, not a percentage MSE guarantee. Prediction serving remains the original causal EMA rule and is scored before current targets are used for training assignment. Original and gated GAUSE use the identical EG update formula; competence and matching do not use affinity updates after branching, as in the earlier baselines.

**Shared acquisition is explicitly controlled:** train task A for 100 updates on persistent learner identity 0 in every arm, using the same SGD, independent quality assessment, causal serving and original quality-weighted EG updates for that learner. The other learner remains unused. Initial model parameters are sampled with the existing initialization seeds/rules. This creates a shared specialist state; it is not original GAUSE's unrestricted first-task allocation policy. It is a common intervention chosen before seeing new outcomes.

At update 100, copy the complete parameters, affinities, EMA, histories, counters, trace prefix and immutable random tapes into all four arms. Matching's declared initial map is (0,1,0,1) for A/B/C/D, balanced and consistent with A's trained learner. No hidden family labels select this map. Every comparison is **conditional on the same controlled A-training history**; it is not an end-to-end benchmark of independent initial discovery policies.

Continue the unchanged nine-block sequence A/B/C/D/A/B/C/D/A, 100 updates each. In the changed condition, A's projection rotates orthogonally at update 400 and stays changed. All other targets and raw input/noise pairing are preserved. Each trajectory has 900 SGD updates and 14,400 gradient examples.

## Fresh environments and compute

Scan seeds 14001..14100 in ascending order using only the generator's family metadata. Canonicalize A's family to 0 and accept the first two environments for each unlabeled grouping 0011, 0101, 0110. Stop when all three strata are filled; no model outcomes influence acceptance. Publish the entire inspected-seed log. Use initialization seeds 4401/4402 and both return conditions: 6×2×2×4 = **96 reporting trajectories**.

Profile two complete four-arm cells first: environment 15001, initialization 4501, both conditions. The profile has eight conceptual trajectories. Reserve four times the slowest cell CPU cost for the 24 reporting cells, use at most two workers and one numerical thread each, and enforce the **7,200 CPU-second ceiling**. No cloud or GPU jobs are authorized.

One common 100-update prefix is executed per cell and copied into its four arms. Reporting therefore has 86,400 conceptual trajectory updates but 79,200 unique executed learning updates. Actual cell CPU is charged once, including all observer diagnostics; per-run shared-prefix/tail/amortized costs are also reported. A dispatch ledger retains conservative reservations for interrupted work without a completed CPU measurement. Parameters/learning opportunities are matched; diagnostic computation is accounted for separately and does not grant an allocator additional information.

## Primary and protected measurements

The primary endpoint is **served pre-update MSE after A acquisition**, rounds 100–899. Full 900-round MSE/cumulative error, acquisition-only error during B/C/D, and post-discovery error during rounds 400–899 are secondary. This separates repair of initial acquisition from behavior on returns without changing the primary endpoint after results are known.

Preserve 54 frozen probe events per trajectory at each block's 0/1/5/20/50/100 updates. Store original A/B/C/D and changed A separately, full competence matrices, checkpoint weights and gradient cosines. The six protected endpoints are served and offline-best: (i) original-A performance immediately after first B training; (ii) unchanged-target zero-shot return performance; (iii) dormant B/C/D performance after first returning A. The first pair directly guards against an acquisition gain that destroys the already learned A. Best-learner values use evaluator-only targets and are not deployable serving algorithms.

Record functional task grouping after first acquisition and at the end, actual recipient switches, recovery curves, local damage/positive transfer on previously seen inactive tasks, and served/best-available/serving-gap decompositions. A new target's initial error is not labeled forgetting its original target. After projection drift, family grouping remains only a coarse compatibility diagnostic.

## Phase-specific gate and failure diagnostics

Separate shared-A training (excluded from gate-effect summaries), new-task acquisition B/C/D, unchanged returns, and changed-A returns. For each state, log qualities, original score, eligibility, original/competence/gated counterfactual winners, actual winner and the measured quality shortfall from the best learner. On the **gated arm's own trajectory**, report:

- How often gating changes the original-score winner at the same state.
- How often the gated winner differs from competence-only, distinguishing strict-quality differences from exact-quality ties; also report singleton versus two-learner eligibility.
- Whether full learning trajectories match competence-only, rather than inferring equivalence from close means.
- Whether the established task incumbent is excluded. Define that incumbent before each return block as the dominant recipient in the last 50 updates of its previous visit, ties resolved by the most recent tied recipient; keep that reference fixed throughout the current block. New tasks have no incumbent. Exclusion alone does not establish that selecting the incumbent would be better.
- Temporal changes in eligibility within a block, labeled as a mixture of learning and sampling effects.

**Sampling variability at a fixed state:** generate two additional independent diagnostic minibatches per round, each with 16 fresh inputs and the same observation-noise distribution. They use separate RNG components from training, quality assessment and frozen probes. Before any SGD update, evaluate both learners on both diagnostic batches, recompute eligibility and counterfactual gated winners, and hold the tie draw fixed. Compare the two diagnostic eligibility sets/winners, and each with the factual minibatch. This isolates minibatch sampling variability at a fixed model state; it does not isolate observation noise from input sampling. These observations are not passed to any allocator or model update.

Each arm has the same diagnostic sampling schedule: 57,600 additional learner-example predictions per conceptual 900-round trajectory. The generator/feedback contract for actual learning is unchanged. Diagnostic buffers and outputs are not hidden model/optimizer parameters; their memory is included in peak RSS and their CPU in profiling and execution totals.

**Local alternative-update diagnostic:** whenever gated GAUSE overrides the original-score winner after A acquisition, compute one additional SGD update on an ephemeral copy of the pre-update models using the original winner instead. Use the same training batch, learning rate and clipping. Compare actual versus alternative frozen-probe losses with the pre-update server held fixed, and compare current-task best-available probe loss. Store the alternative losses and extra assessment-gradient count; discard the copied models immediately. No shadow outcome affects learning, affinities or serving.

Call the actual gate update locally dominated on this diagnostic only when the original-winner alternative lowers mean loss on seen dormant tasks by more than 1e-8 and is no worse on current-task best-available loss within 1e-8. This is a finite-probe, one-step diagnostic, not a claim about a complete alternative trajectory or future optimality. Report new-task and return phases separately. Shadow computation is offline assessment work, separately charged; each actual algorithm still receives one SGD update per round.

## Predefined statistical decisions

Average the two initializations within each of six environments. For candidate C and baseline B define relative harm d_e=(L_C,e−L_B,e)/L_B,e; negative favors C. Report all six effects, three grouping means, 95% paired Student-t intervals with df=5, and the earlier 64-resample stratified percentile sensitivity intervals. These are exploratory small-sample intervals without multiplicity-adjusted confirmatory claims. Neither rounds, probe events nor noise replicates are independent environmental replications.

A practical benefit requires at least **10% mean relative primary-error reduction**, a 95% t interval below zero, improvement in at least four of six environments and in all three grouping means, in both return conditions. Protection requires that none of the six protected endpoints be worse in any environment by more than max(.01 absolute MSE, 10% of that comparator).

- **Repair supported:** gated GAUSE passes benefit and protection against original GAUSE in both conditions.
- **GAUSE-specific justification:** it also passes the same benefit/protection criteria against both competence-only and matching. Repair alone is insufficient.
- **Competitive but not superior:** separately report prediction noninferiority with a +5% one-sided 95% relative-harm bound and the same protection guard. Prediction equivalence requires a 90% two-sided interval wholly within ±5%; nonsignificance is not equivalence. These percentages concern MSE, unlike delta's quality points.
- **Tradeoff:** an acquisition gain with protected retention damage cannot pass the joint screen, even if its primary error improves.
- **Inconclusive:** wide intervals remain inconclusive; no automatic extension or retuning is allowed.

Report whether affinity actually affects gated choices and whether any such influence improves outcomes over competence-only. The gate's immediate competence bound is checked per eligible decision, but it is not itself a success criterion for future learning.

## Verification, locks and stopping boundary

Before reporting, verify the derivations, saved-state score decomposition, constrained winner selection, eligibility boundaries, learner-label invariance, unchanged original/competence/matching steps, identical shared prefixes, causal serving, diagnostic and shadow-update noninterference, exact checkpoint resume and correct phase/incumbent definitions. Reuse the prior generator learnability evidence; no new generator selection is performed. Lock protocol, code, inherited settings and environment selection before reporting. Preserve complete source snapshots, raw traces, diagnostic batches' generation identity, checkpoints, aggregate tables and figures.

Stop after this 96-trajectory study and its report. If the candidate fails beyond simpler alternatives, discuss an interference-aware learning-allocation objective as a future direction, without implementing or running it. No broader M2/M4 sweep, additional gate modification, downstream application or GAUSE v5 release is part of this authorization.
