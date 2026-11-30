# Stage 3 prereport protocol — stable learning allocation

## Authority and preservation

The controlling instruction is [USER_STAGE3_DIRECTIVE.md](USER_STAGE3_DIRECTIVE.md). Prior reference commit: `e646323d9cdd9839ad51b5e9e273a4ae1d936d13`. Preserve every historical and Stage 2 artifact; archive the root README before the explicitly authorized update. New work is isolated in this directory. This protocol, design review, mathematical specification, configuration and scientific sources are hashed after development preflight and before reporting. This is a timestamped repository protocol lock, not an externally registered preregistration.

## Fixed design

Five policies: continuous gated GAUSE, persistent gated GAUSE, continuous competence-only, persistent competence-only, and existing adaptive balanced matching. Two updates: SGD and A-GEM. No replay, monolith, new router, drift detector, responsibility transfer or additional interval arm is added.

Each persistent policy selects at the first observed update of a task visit, then after each ten completed updates in that visit. It holds the selected persistent identity between these reassessments. The interval is **10**, fixed without sweeping. A change in the observed task resets the causal visit counter and immediately permits selection. The allocator does not receive hidden families, drift condition, future schedule or evaluator data. Continuous policies and matching retain their exact current-feedback and tie semantics.

The quality gate delta=.05 holds only at gated selection rounds, not on held rounds. Record current committed quality, maximum quality, shortfall, excess over delta, violation flags and same-state continuous winner on every round. Record assigned/current-continuous score and change since selection. Original affinity/EG updates use the actual committed learner and independent post-update quality on every gated update. There is no emergency override when the gate is violated.

## Unchanged learning environment and information contract

Use the exact Stage 2 nonlinear generator, eight continuous plus four task-label inputs, two homogeneous width-16 tanh learners, total 448 trainable parameters, noise .1, 16-example training and independent quality batches, lr=.1, global clip=10, EMA=.2, quality scale=1.01, lambda=1.5, inherited EG rate, matching switch cost=.03 and balanced two-task-per-learner map constraint. Retain ABCDABCDA, 100 updates/visit, 900 commits. Conditions: unchanged; inherited A projection drift from its first return. Pair exogenous inputs/noise across conditions and the seed-indexed tapes across arms.

The update kernel is the exact Stage 2 Python code object with an isolated allocation-function binding; the original module/global namespace is untouched. Its gradient, A-GEM projection, clipping, single commit, independent quality assessment, affinity update, EMA update, recipient history, FIFO insertion and resource instrumentation remain unchanged. Dependencies are source locked.

Retain training-only FIFO size 32/task, at most 128 examples. Retain the last-completed-visit dominant recipient over its final 50 updates, with most-recent tied identity; finalize only on an observed transition. Retain task-balanced sampling of up to 16 inactive historical examples using the same deterministic priority/order tapes. No eligible history reduces A-GEM exactly to SGD. Exclude current task history; do not reset memory on evaluator drift flags. Independent quality and evaluation examples never enter replay or allocation. The historical owner remains a proxy, not verified retention responsibility.

Prediction serving chooses from the old EMA before the current target. All expert current predictions still feed the inherited EMA after observation, including on held rounds. Persistence therefore saves assignment decisions, not the model forwards needed by this feedback contract. Same-state continuous choices on held rounds are counted as observer assignment computations.

## Controlled acquisition and seeds

Force identity 0 to learn the first 100 A updates with the inherited affinity update. Copy the full compatible learning state, memory, prefix traces/events and absolute-round tapes into all ten arms. Treatment policy is the only branch configuration change. SGD/A-GEM coincide during this prefix because no inactive history exists. Matching starts at the inherited map `[0,1,0,1]`, not a family-informed map. The primary comparison is continuation conditional on initial A acquisition.

Development uses already inspected Stage 2 environments 26001, 26002, 26008 (one per pairing) with initialization 6401. Profile 26001 unchanged once; preflight all three in both conditions, 60 trajectories. No tuning on outcomes.

Audit all prior tracked research JSON/JSONL seed fields. Reporting candidates are ascending 36001–36200. Select the first four per unlabeled pairing 0011 (AB/CD), 0101 (AC/BD), 0110 (AD/BC), recording every inspected candidate. Metadata only determines acceptance. Use initialization seeds 8401 and 8402, both conditions, all ten configurations: **12 × 2 × 2 × 10 = 480** reporting trajectories. No reporting model fits precede the lock. Inference is conditional on these initialization seeds and the balanced synthetic environment family.

## Metrics and observers

Primary: mean causal pre-update served MSE on zero-indexed rounds 100–899. Retain all 900-round cumulative loss, acquisition B/C/D, unchanged returns, changed-A error, per-task means, final macro error, original-A forgetting and changed-A recovery as separate quantities. Six protected endpoints: served and best task-average capability for original A after B, zero-shot unchanged-task returns, and dormant B/C/D after first A return. The capability measure minimizes whole-task expert averages, never per-example target-informed choices.

Retain Stage 2 independent diagnostic probes and the fixed 126-step before/after/shadow schedule; retain 54 evaluation checkpoints at updates 0,1,5,20,50,100 per visit. Observer-only probes and shadows do not alter learning. Track conflict, energy, clipping, local damage/transfer, grouping and serving gap with their prior qualifications. Grouping after drift is a metadata diagnostic, not proof that a map is optimal.

Add common ten-update observation windows to all policies. At window start save the independent before matrix and current causal server; after ten updates save recipient, population-best and served improvement on the same task probe. For continuous policies these are observation windows, not enforced commitments. An observed early transition closes a partial window; an interrupted run retains an open window for exact resumption. Reporting visits happen to be divisible by ten, producing 90 windows/trajectory. These additional observer forwards are counted. No window outcome is fed back.

Publish actual-recipient duration records, within-visit switches, revisit recipient changes, matching map changes, serving switches, protection-map changes, reassessment count, gate violations, shortfall, same-state disagreement and changes in quality/score during commitment. Publish per-window online loss, independent-probe learning improvement and switch flags/counts. Associations between switching and subsequent improvement are descriptive and potentially confounded; same-state counterfactual decisions are not full alternative trajectories.

## Statistical family and decision rule

The independent unit is the environment (n=12). Average two initializations first. Analyze conditions separately. Report all twelve paired effects and all three four-environment strata.

Primary contrasts under each rule and condition:

- A: persistent versus continuous gated GAUSE.
- B: persistent versus continuous competence-only.
- C: persistent gated GAUSE versus persistent competence-only.
- D: persistent gated GAUSE versus matching.

This is one **16-comparison family**, not all pairwise comparisons. For each, compute candidate-minus-reference divided by reference primary MSE per environment; average those twelve relative effects. Use two-sided Student-t 95% intervals with df=11 and two-sided p values. Label intervals unadjusted; Holm-adjust p across the 16 tests. They are screening summaries under a balanced synthetic design, not evidence of universal generalization.

Four interactions (gated/competence × unchanged/changed) use the absolute MSE difference-in-differences stated in the directive, with a separate Holm family of four. A favorable interaction is not an overall advantage over matching. Direct A-GEM-versus-SGD means are descriptive; do not add post-hoc primary hypotheses.

Retain the 10% practical prediction-benefit margin. Strong benefit requires mean paired effect <=-.10, CI upper bound <0, Holm p<.05, at least 8/12 environments improving (the same two-thirds fraction as Stage 2), every stratum mean improving, and all retention guards passing. For **each environment and each of six endpoints**, allowable candidate degradation is `max(.01,.10*reference_endpoint)` after averaging initializations. Do not replace these guards by an aggregate mean. No optional retention-led success or equivalence claim is introduced. To support affinity under a given rule/condition, both C and D must pass; a claim across both return conditions requires both to pass in both conditions. Wide intervals or failed thresholds do not establish equivalence.

## Secondary offline Stage 2 analysis

Use only saved Stage 2 trajectories and deterministic regeneration of their independent probe reference distributions; do not fit or update models. This is a separate diagnostic data set, not twelve new Stage 3 environments.

1. Verify replay's saved squared-direction norm from `.25||g||² + .25||m||² + .5g·m`. Summarize its components and associations with the existing same-state unrestricted-SGD loss sacrifice at observed steps. This cannot identify the absent half-step-only control.
2. Summarize served/capability damage and transfer by phase/environment for SGD/A-GEM, preserving denominators and paired environment/init structure.
3. Compare all saved retention endpoints for protected versus SGD systems and flag cases of improved capability but worse served loss; retain the full comparison table, not only selected cases.
4. At acquired inactive tasks on evaluation checkpoints t>=400, define apparent redundancy as expert-loss gap <=5% of zero-predictor probe MSE. Report whether both experts have loss <=25%, <=50% and <=75% of that baseline; all thresholds are fixed here before offline calculation. These operational thresholds are not capability guarantees.
5. Compare the stored causal historical protection owner with the actual best task-average expert; report agreement, excess loss and sample counts. Do not count repeated tasks/checkpoints as independent replications or implement a new owner/router.

## Resources, failures and locking

Ceiling: **7,200 CPU-seconds** for this Stage 3 investigation, separate from completed Stage 2 consumption. Include tests, profile/preflight, reporting, worker observers, analysis/offline/verification and failed attempts. At most two workers and one numerical-library thread each. No paid infrastructure or GPU work.

Reserve CPU before dispatch; retain conservative full reservations on unknown interrupted work. Worker CPU timers enforce per-cell bounds. Profile reserves 180 CPU-seconds; later reservations use four times the worst measured development cell. Require incurred charges + 48 reporting reservations + 120 seconds verification/coordinator headroom below the ceiling. If it does not fit, explain the issue before changing the design. No weakened validity or favorable task selection.

Record model parameter/storage bytes, FIFO and metadata, actual gradient-example counts, learner-example forwards/backwards, native and observer assignment calls, observer probe/shadow work, CPU and process RSS. Native choice counts exclude the forced prefix: 800 continuous/matching, 80 persistent. Extra same-state choices are observer calls. Ten conceptual 900-update trajectories share a physically computed 100-step prefix: 8,100 unique versus 9,000 conceptual commits/cell. Equal commits and capacity do not imply equal native compute.

Before reporting: baseline equivalence, gate timing, transition timing, persistent identities, checkpoint resumption inside commitments, observer noninterference, mathematical inherited tests, finite preflight outputs, causal memory checks, counters and CPU projection must pass. Lock all scientific code, protocol and seed configuration. Preserve any failure/correction before locking. After reporting verify raw hashes, all 480 identities, counters, prefixes, unchanged historical files, statistics, figures and delivery manifest. Update completion boxes only when verified. Publish to GitHub main, verify the remote commit, and **stop before Stage 4**.
