# Stage 5C locked scientific protocol

This study changes **only the feasible ownership-map set** within each preserved benchmark. A: six balanced maps (two parents each); B: fourteen nonempty maps (one to three each); C: all sixteen maps, including zero ownership. Labels and expert identities remain fixed. The objective is mean parent EMA loss plus the existing switch cost times fraction of changed owners. Incumbents win exact ties; otherwise lexicographic persistent-identity order matches the inherited six-map ordering. Initial map [0,1,0,1], first 100 updates forced to expert 0, unchanged.

A zero-owner expert is scored and may serve predictions or receive later assignments. It is not reset, deleted or forced to explore. Learning, serving and historical protection are separate. No competence/hybrid estimator, affinity intervention, migration, capacity score or new protection mechanism is introduced. Legacy observer bookkeeping is retained unchanged where required for trajectory/evidence parity; no M4 comparison is reopened.

## Separate benchmark contracts

Original: exact Stage 2 engine/generator, ABCDABCDA, 100 steps/visit, 900 commits, 16 train +16 independent quality examples, pre-update training-loss EMA, learning rate .1, switch cost .03, EMA rate .2, 128 replay examples, two width-16 tanh experts/448 weights. Both unchanged and changed-A conditions. Matching receives four task labels. Original old/new A is not an observed version interface; its historical retention endpoints remain unchanged.

Calibration: exact Stage 5A functions, twelve visits A0,B,C,D,A1,B,A0,C,D,A1,A0,B, 1,200 commits, .03 learning rate/.1 switch cost/.2 EMA rate, 16 training and quality split 8 scoring/4 discovery/4 audit, pre-update scoring EMA, observed version tokens, separate A0/A1 evidence and protection, seven replay plus sixteen assessment examples per capability and 1,456 metadata bytes, total 14,336 packed bytes. Four-parent ownership uses the latest observed version's EMA; versions do not become independent matching slots. The previously observed current context updates pointers before prediction; serving uses prior EMA, allocation uses newly observed pre-update scoring losses. Unknown-context and original observer instrumentation are inherited, not new policy inputs.

No settings harmonization. Across-family differences confound generator, schedule, feedback, memory and hyperparameters, so they cannot isolate the effect of task structure. All effects compare policies **within** family, condition and update rule.

## Reporting sample and acquisition

Original: twelve fresh environments, four per actual hidden pairing stratum, two fresh initializations, two conditions, three policies and SGD/A-GEM: 288 trajectories. Calibration: twelve independent fresh environments without artificial strata, two initializations, three policies and SGD/A-GEM: 144 trajectories. Total 432. Enumerate unused candidates from ≥61001 for original environments using metadata only; accept first four per pairing. Choose first twelve unused seeds ≥71001 for calibration, and first two unused seeds ≥81001 as shared initialization identifiers. Exclude all prior documented seed values and conservative tracked numeric literals; preserve inspected/accepted provenance. No selection by performance.

Previously observed original environment 26005/initialization 6402 and calibration environment 51001/initialization 51008 supply full baseline parity and a bounded six-configuration preflight (both original conditions). No reporting seed is used before locks. Common forced A acquisition is exact across policies and update rules. It may be physically rerun for simple independent checkpoints; all 900/1200 updates are then charged, with no unreported reuse or claim that a zero-owner expert vanished.

## Primary estimand and inference

Primary prediction: causal served minibatch MSE after the shared first 100 updates (original rounds indexed 100–899, calibration 100–1199). Also report all-round MSE, B/C/D acquisition, current-version returns, per-capability losses and cumulative loss. Population-best minibatch prediction is a diagnostic, never a serving policy.

Primary family: nonempty versus balanced and unrestricted versus balanced, crossed with two update rules and three benchmark contexts (original unchanged, original changed, calibration): **12 contrasts**. Average the two initializations **before** calculating each environment's relative effect (candidate−balanced)/balanced. Twelve paired environments per contrast. Report mean relative effect, absolute outcomes/differences, two-sided Student-t 95% intervals (df=11), two-sided p-values with Holm adjustment across the twelve primary contrasts. Supply Bonferroni simultaneous 95% intervals for transparency. Original pairing-stratum means are descriptive and part of the established consistency gate; calibration has no strata. No checkpoint-level pseudo-replication.

Strong prediction benefit requires every condition: mean paired relative effect ≤−10%, unadjusted 95% upper bound <0, Holm p<.05, ≥8/12 environments improve, all three original stratum means improve where applicable, and **every protected endpoint in every environment** passes its practical retention guard. The guard is candidate−balanced ≤ max(.01,.1×balanced endpoint), after averaging initializations. A failed guard is not canceled by another environment. No retention-led exception. Failure to demonstrate superiority does not prove equivalence.

Nonempty versus unrestricted is a separate **secondary** six-contrast family with its own Holm adjustment, intervals and environment results; it does not establish primary success or select a post-hoc winner. No additional interaction or hyperparameter search is authorized.

## Protected endpoints fixed before outcomes

Original: retain the six Stage 2–3 endpoints exactly: A-after-B served/best; mean zero-shot unchanged-return served/best (changed-A visits excluded in changed condition); B/C/D mean dormant-after-first-A-return served/best. Use the inherited diagnostic summarizer without redefining these historical endpoints. All original old-A probes remain in raw matrices but are not misrepresented as observable version-specific serving after drift.

Calibration: ten explicitly fixed loss endpoints, each measured both as causal EMA-served and population-best whole-capability probe MSE, giving **20 guards per environment**:

1. A0 after B first acquisition (end visit 1).
2. A0 after first A1 acquisition (end visit 4).
3. B/C/D macro after first A1 acquisition (end visit 4).
4. A0 before its first recurrence (start visit 6).
5. A0 before its second recurrence (start visit 10).
6. A1 before its recurrence (start visit 9).
7. Mean B/C/D zero-shot recurrence loss (start visits 5,7,8,11; visit-weighted as specified).
8. A0 at the final checkpoint (end visit 11).
9. A1 at the final checkpoint (end visit 11).
10. B/C/D macro at the final checkpoint (end visit 11).

A0 is never retired. Separate old/new A guards prevent one version's improvement hiding the other's loss; two A0 recurrence guards avoid pooling its two returns. B/C/D macro/return guards retain the established macro endpoint logic; individual task/visit losses are additionally reported, and their harms remain visible even if a macro guard passes. First A1 acquisition progress is reported separately, not mislabeled as retention of an already learned version.

## Allocation and learning diagnostics

Record every owner map, recipient, causal server and historical protection map. Report labeled ownership counts 2/2, 3/1, 1/3, 4/0, 0/4: post-prefix frequency, contiguous episode lengths, maxima and end state. Also report actual commits by expert, fraction of updates, no-update run duration, prediction-serving utilization, map/owner changes, within-visit recipient switches, and episodes of zero ownership. Task ownership is not update throughput or measured neural capacity. Fixed-schedule demand can give an owned expert no updates for a long visit.

At the established probe times 0,1,5,20,50,100 per visit, report active capability loss for each expert, population best, causal served loss and recovery. Calibration adds read-only evaluator forwards at 1/5; 20/50/100 use existing ten-step saved checks. Additional evaluations are counted outside the common learner state and never enter policy decisions. Original evaluation/gradient observers remain inherited and counted, including their uncommitted shadow diagnostics.

A previously undertrained expert is descriptively defined as <50 cumulative committed updates at visit start (fixed, no intervention). Log its start/end active-task loss, updates during the visit and acquisition progress. No forced backup warmup or hidden exploration follows from this label. Record original parent-family allocations and calibration B/C/A parent groupings descriptively; do not label any specific 3/1 map optimal.

Capability acquisition is evaluator-defined at first visit end when population-best loss ≤.5 zero-reference loss. Original uses the fixed evaluator zero-predictor MSE per target; calibration uses its frozen causal first-64-scoring reference, only after that capability has been observed. Record subsequently retained/lost acquired capabilities at visit endpoints. Also report capabilities that become adequate at any later visit end as a separate ever-acquired measure; do not relabel these as first-visit successes. This is descriptive coverage, not M4 safety certification. Report per-version forgetting relative to its best earlier visit-end loss and compare final/return coverage. Original changed-A and observed calibration A1 are distinct interfaces, not interchangeable version tests.

Record historical-recipient protection composition, replay examples, A-GEM projection fraction and raw projected/current gradient energy ratio (zero-gradient states undefined), with clipping separately recorded. A first-order aggregate projection is not a guarantee about each retained capability. Describe concentration together with acquisition/retention, without assuming it is harmful or asserting a causal mediator from an association.

## Verification, profile and resource gates

Before reporting: exact balanced full-trajectory parity with preserved Stage 2 and Stage 5A implementations; optimizer enumeration/ties/penalties/unrestricted decomposition; persistent-identity storage permutation; shared prefixes; causal serving and scoring; version pointers; historical protection/replay/projection; audit isolation; memory counts; checkpoints; evaluator noninterference; finite states; exactly one commit per round. Pure floating-point separable-solution tests avoid interpreting sub-ulp ties as meaningful challenger advantages; documented decimal exact ties retain incumbents.

Use one worker and one numerical-library thread (never more than two workers). Profile before reporting. The complete reporting projection plus verification/analysis reserve must fit 7,200 CPU seconds. Charge tests, full baseline references, preflight, failures, all reporting, analysis and verification; 120 seconds conservatively covers routine editing/read-only shell work/publication. Preserve failed attempts; no rerun or discarded reporting trajectory without explicit recorded cause and budget. Stop if a material unresolved design/resource problem would require changing the question.

Sources, scientific protocol, seeds and configurations are locked prospectively after parity/preflight and before reporting. Preserve every prior artifact and archive the previous README. Publish the complete verified package to main and stop. No capacity-demand score, soft balance, estimator sweep, new protection, compositional implementation or control experiment follows automatically.
