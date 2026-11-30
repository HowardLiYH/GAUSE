# Bounded M2 result: damage estimation works, but matching remains stronger

**Decision: do not adopt gain-minus-damage as the primary allocator or advance it as a successful GAUSE revision.** The damage term has a clear, useful effect relative to gain-only preview, including improved subsequent retention. Nevertheless, the resulting allocator loses to ordinary matching in every reporting environment on primary prediction error, fails the retention guard against both matching baselines, and costs more natively. The locked general-success criterion is not met.

The study is complete: six fresh environments × two initializations × two return conditions × four arms = **96 reporting trajectories**, after a separate successful preflight. No hyperparameter selection, broader sweep, downstream application, affinity addition or further algorithm change followed the result.

## What this tested, in simple terms

Matching asks which learner currently fits each task, with a balanced assignment and a switching cost. Gain-only preview asks which learner's next update would improve the population's best available current-task prediction most. Gain-minus-damage also asks how much that update would damage the population's best available performance on remembered tasks.

This distinction matters. A learner can improve individually while still being worse than another learner; then the population minimum does not improve. Conversely, one learner can forget without losing the population's capability if another learner still covers that task. The objective explicitly measures these population effects, using the minimum **after** each learner's task-average loss is calculated.

For candidate recipient i, the locked rule was U_i = G_i − D_i: current population gain minus the **sum of positive** inactive-task population loss increases. The coefficient was one. Both preview arms evaluated identical candidate updates and assessment datasets; only the subtraction of D changed selection. The winner's precomputed parameters were committed once, even if every utility was negative. No replay gradients or affinity scores entered the decision.

The full definitions, derivations, constrained-optimization interpretation, conservative bound U_i ≤ equal-task empirical improvement, and estimator-error assumptions are in [MATHEMATICS.md](MATHEMATICS.md). These are one-step empirical properties, not guarantees about future retention or the causal server.

## Design and fairness

The fixed neural population has two width-16 tanh learners, 448 float64 parameters, learning rate .1, gradient clipping at 10, and 900 rounds of A/B/C/D/A/B/C/D/A. A either returns unchanged or changes at round 400. The six seeds are 16001, 16002, 16003, 16004, 16005 and 16009; the ascending metadata-only scan selected two per grouping. Initializations are 4601 and 4602. The hidden family and change metadata never reach allocation.

A receives 100 identical controlled updates before the four arms branch from byte-identical complete checkpoints. This is a conditional comparison after controlled A training. The task generator, architecture, learning rate, causal EMA prediction server, learning opportunities and random tapes are inherited. Balanced matching has a structural prior well suited to this generator's two balanced task families; the result should not be generalized to arbitrary streams or population sizes.

Each round exposes 16 gradient examples and a distinct 16-example assessment batch. A shared FIFO holds at most 32 past assessment examples per task. Current-task assessment uses the fresh batch; inactive tasks use their prior FIFO; examples enter memory only after allocation and commit. Drift refreshes A's buffer naturally in two rounds, with no privileged reset. Memory never trains a learner. All arms have the same permitted observations and memory allowance. Memory-refreshed matching has a separate compatibility matrix; it cannot change the common serving estimator.

Independent 32-example diagnostic probes evaluate both candidate outcomes afterward, and separate 256-example evaluation probes measure retained capability and served performance. Neither enters the allocator. A privileged argmax-reference-U is recorded only at the actual trajectory's state; no privileged learning trajectory is run. [PROTOCOL.md](PROTOCOL.md) fixes timing, resources, uncertainty and decision rules.

## Primary prediction result

Lower MSE is better. The primary endpoint excludes the shared A prefix. Rows below average initialization within environment and then average the six environments. “Return MSE” averages rounds 400–899.

| A return | Arm | Primary MSE | Acquisition MSE, B/C/D | Return MSE |
|---|---|---:|---:|---:|
| Unchanged | Matching | 0.21685 | 0.37301 | 0.12316 |
| Unchanged | Memory matching | 0.24052 | 0.42631 | 0.12904 |
| Unchanged | Gain preview | 0.39643 | 0.55748 | 0.29980 |
| Unchanged | Gain − damage | 0.24242 | 0.41957 | 0.13612 |
| Changed | Matching | 0.35497 | 0.37301 | 0.34414 |
| Changed | Memory matching | 0.38725 | 0.42631 | 0.36381 |
| Changed | Gain preview | 0.54173 | 0.55748 | 0.53228 |
| Changed | Gain − damage | 0.41560 | 0.41957 | 0.41322 |

Relative harm is computed within each environment before averaging; it is not the ratio of the table's grand means. Negative favors gain-minus-damage. Intervals are paired 95% t intervals with six environment units (df=5), without multiplicity adjustment.

| Compared with | A return | Relative primary harm | 95% interval | Environments improved | Prediction + retention decision |
|---|---|---:|---:|---:|---|
| Matching | Unchanged | +11.93% | [+5.27%, +18.60%] | 0/6 | Fail |
| Matching | Changed | +16.87% | [+9.44%, +24.30%] | 0/6 | Fail |
| Memory matching | Unchanged | +3.02% | [−10.80%, +16.83%] | 2/6 | Fail; prediction comparison inconclusive |
| Memory matching | Changed | +8.17% | [−5.86%, +22.20%] | 2/6 | Fail; prediction comparison inconclusive |
| Gain preview | Unchanged | −38.35% | [−43.31%, −33.39%] | 6/6 | Pass |
| Gain preview | Changed | −22.90% | [−36.44%, −9.36%] | 6/6 | Pass |

Against gain preview, both conditions meet the locked 10% mean-improvement threshold, negative upper confidence bound, ≥4/6 environments, all-grouping consistency and retention protection. The changed-condition interval need not lie entirely below −10%: the locked criterion requires the mean ≤−10% and upper bound <0. No threshold was changed after observing results.

Against either matching baseline, the joint criterion fails. The wide memory-matching intervals do not establish superiority, equivalence or noninferiority. Ordinary matching's advantage is consistent across all six environments and both conditions. [All paired effects and sensitivity intervals](results/reporting/paired_comparisons.csv), [locked decisions](results/reporting/decisions.json).

![Primary paired environment effects](figures/paired_effects.png)

## Retention, reactivation and drift

| Endpoint | Matching | Memory matching | Gain preview | Gain − damage |
|---|---:|---:|---:|---:|
| A served loss after B | 0.42725 | 0.62693 | 0.83984 | 0.50029 |
| Unchanged-condition zero-shot return, served | 0.41204 | 0.46253 | 0.96622 | 0.42094 |
| B/C/D after unchanged A, served | 0.31033 | 0.34609 | 0.93445 | 0.36670 |
| B/C/D after unchanged A, best available | 0.31033 | 0.34609 | 0.85807 | 0.36670 |
| B/C/D after changed A, served | 0.62640 | 0.67784 | 1.19738 | 0.73995 |
| B/C/D after changed A, best available | 0.61624 | 0.66714 | 1.10149 | 0.69154 |

Subtracting damage improves retention over gain-only preview and passes **all six protected endpoints in every environment** against that control, under the fixed tolerance max(.01,10% baseline). It does not meet that guard against either matching baseline. For example, dormant served loss after unchanged A is 17.60% higher than matching on the paired environment measure (95% interval +7.40% to +27.80%). After changed A it is 18.01% higher (+0.15% to +35.87%). The complete failing endpoint/environment lists are preserved in the decision file.

This is therefore not a demonstrated retention-versus-prediction trade-off that favors the new method over matching. There are individual favorable endpoints, but no general retention benefit to offset the higher computation. Serving gaps are separated from best available population capability: after changed A, gain-minus-damage has mean served loss .73995 and best-available .69154, a .04841 serving gap. Removing that gap would still not make its mean dormant capability better than matching's .61624.

The new-target loss at changed A's arrival is not treated as forgetting of old A. Recovery curves expose the transient: early changed-A loss can be lower under the new method, while matching finishes the 100-update adaptation with lower loss. [Recovery figure](figures/recovery.png), [all block metrics](results/reporting/block_metrics.csv), [all evaluation losses](results/reporting/event_metrics.csv).

## Does the damage estimate work?

The successful separate preflight used environment 17001 and initialization 4701, both conditions, all four arms. There were 6,400 post-prefix candidate observations for estimator checks, zero candidate-commit discrepancy, finite/nonconstant estimates and both harmful/nonharmful reference outcomes. Pooled preflight damage correlation was .9166. Accuracy was not a tuning or pass threshold.

Reporting diagnostics below are on gain-minus-damage trajectories. Each statistic is computed within environment using both initializations, then averaged across six environments. Counts/candidates are not independent statistical replications. “Changed / unchanged return” means B/C/D returns in the changed-A condition; “changed A” contains its two active return blocks. Acquisition rows are identical across conditions because their pre-drift histories are identical.

| Condition / phase | Damage Pearson | Damage Spearman | Gain MAE | Damage MAE | Harmful precision | Harmful recall | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Either / new tasks | .930 | .879 | .0206 | .0390 | .881 | .907 | .862 |
| Unchanged / returns | .945 | .916 | .0100 | .0764 | .893 | .895 | .778 |
| Changed / unchanged returns | .885 | .832 | .0143 | .0741 | .871 | .898 | .787 |
| Changed / changed A | .916 | .881 | .0477 | .0677 | .876 | .893 | .814 |

The damage estimates contain substantial information, with remaining classification and calibration error. High Pearson correlation alone is not exact calibration, correct utility ranking, or a guarantee about long-run outcomes. A candidate is classified harmful when independent damage exceeds the fixed 1e−8 threshold. The reference probes are independent finite samples, not exact population expectations. Gain-only diagnostics, gain RMSE/bias, confusion counts and per-environment results are also published.

| Condition / phase | D changes gain winner | All U negative | Overrides reduce reference damage | Chosen less damaging than rejected | Agreement with privileged U winner |
|---|---:|---:|---:|---:|---:|
| Either / new tasks | 37.94% | 44.83% | 94.06% | 82.67% | 87.56% |
| Unchanged / returns | 46.25% | 62.05% | 98.86% | 97.62% | 97.85% |
| Changed / unchanged returns | 43.47% | 59.53% | 90.35% | 87.64% | 89.42% |
| Changed / changed A | 38.88% | 55.08% | 95.53% | 85.67% | 85.92% |

Here “override” compares U and G at the **same actual state**; it does not compare two independently evolved histories. Reference damage nevertheless increases on 1.03–7.52% of those overrides, depending on phase; ties account for the remainder. The full utility-versus-gain trajectories provide the evidence for subsequent retention improvement. Favorable local examples alone would not establish it.

Independent one-step utility regret against the privileged choice is .00473 in acquisition, .00109 on unchanged-condition returns, .00638 on unchanged returns after drift, and .01430 on changed A. The privileged choice has not been rolled out as an oracle baseline. Thus these diagnostics do not tell us whether perfect estimation of the same objective would beat matching over a complete trajectory.

Exact and near utility ties (difference ≤1e−8) occurred on zero post-prefix utility rounds. All-negative choices were common, so the mandatory update often selected the least bad estimated option. Negative U is not proof that total task loss increased: U deliberately ignores positive transfer. Selected independent positive transfer averaged .00882–.03113 per round by phase. Both positive and negative effects are in the raw traces and phase tables.

Across phases, 31.48–39.09% of preview candidates improved their individual current-task assessment while giving exactly zero population gain. This verifies the population-minimum distinction in actual runs; it is consistent with one-step blindness to developing a weaker learner, but does not isolate that as the causal source of the performance gap. Family grouping after initial discovery was 12/12 for each matching method, 1/12 for gain-only and 8/12 for gain-minus-damage. Grouping is descriptive and was never the optimization target.

Same-state matching diagnostics use the trajectory's stored map (the initial map remains stored for preview arms), not a reconstructed matching trajectory. Their agreement rates cannot be interpreted as matching's counterfactual long-run performance. [Candidate estimates](results/reporting/candidate_diagnostics.csv), [choice diagnostics](results/reporting/choice_diagnostics.csv), [environment summaries](results/reporting/estimation_by_environment.csv).

## Native resources and total budget

Per complete 900-round trajectory, including the common 100-round prefix:

| Resource | Matching | Memory matching | Gain preview | Gain − damage |
|---|---:|---:|---:|---:|
| Committed SGD updates | 900 | 900 | 900 | 900 |
| Native gradients computed | 900 | 900 | 1,700 | 1,700 |
| Native learner-example forwards | 43,200 | 203,200 | 350,400 | 350,400 |
| Assessment learner-example forwards | 14,400 | 174,400 | 321,600 | 321,600 |
| FIFO example reads, once per assessment dataset | 0 | 67,200 | 67,200 | 67,200 |
| Candidate parameter bytes created, cumulative | 1,612,800 | 1,612,800 | 3,046,400 | 3,046,400 |
| Mean measured native CPU seconds | .1528 | .2573 | .3249 | .3299 |
| Mean observer round CPU seconds | .5763 | .4772 | .4537 | .4599 |

Every arm has 28,800 observed examples (14,400 gradient + 14,400 assessment), 128 FIFO slots, 13,312 FIFO data bytes plus 1,056 timestamps/count bytes, and 18,320 bytes of persistent numeric state including parameters and allocator bookkeeping. Temporary candidate bytes above are cumulative allocation volume, not peak memory. Each learner parameter vector is 1,792 bytes; preview holds two candidate vectors. Gradient caches and other temporaries are not fully modeled by this parameter-copy counter. Process peak RSS includes Python, stream generation, observers and earlier cells in a reused worker; it cannot establish an arm's intrinsic peak-memory advantage.

Gain-minus-damage uses about **2.16× the native CPU**, **1.89× native gradients**, and **8.11× learner-example forwards** of matching in this implementation. Against the equal-preview control it has identical counted operations and similar native time. These tiny-network timings are descriptive, not a hardware-independent complexity claim. No computational-superiority claim is made.

Observers are not free: matching receives 900 discarded candidate gradients per conceptual trajectory; previews receive 100, all from the common prefix. All conceptual trajectories therefore have 1,800 native-plus-observer candidate gradients. The 54 frozen evaluation events separately account for 138,240 learner-example forwards and 432 diagnostic gradients per trajectory. Event evaluation, checkpointing and stream construction are included in worker CPU; round-only timers omit them. Shared prefixes reduce actual reporting learning from 86,400 conceptual updates to **79,200 unique committed updates**. Prefix computations/timers appearing in four records were physically run once per cell.

The reporting worker CPU was **128.752 seconds**, using at most two workers and one numerical thread each; reporting wall time was 68.130 seconds. Accepted preflight plus reporting consumed 139.782 measured worker CPU-seconds. The earlier completed preflight consumed another 10.190 seconds. With a conservative 360-second charge for the first interrupted attempt, the final budget charge was **509.972 CPU-seconds (8.50 CPU-minutes)**, below 7,200 seconds. The ceiling/ledger covers experimental worker computation, including observers, rather than document writing, unit tests or offline verification. [Full resources](results/reporting/run_metrics.csv), [manifest](results/reporting/manifest.json), [budget ledger](results/reporting/budget_ledger.json).

## Verification and preserved attempts

**158 tests pass**, including 22 tests in this new module and the 136 earlier checks. Tests cover literal SGD candidate fidelity, candidate isolation, exact matching/prefix reproduction, causal serving, independent assessment/FIFO rules, equal-preview costs, observer noninterference, seeded ties, identity permutation, all-negative commitment, exact checkpoint resume and complete trace/JSON output.

Read-only reconstruction verified all 86,400 conceptual reporting decisions and serving histories, all 38,400 preview decisions, FIFO contents from observed assessments, cost counters, all raw hashes, source snapshots, 24 four-way byte-identical branch groups, and 48 condition pairs with identical first 400 numerical updates (timing fields excluded). All **5,184 evaluation matrices** were independently recomputed from saved weights. A separate statistical audit reconstructed all 320 paired comparison rows and the five comparison decisions from run summaries. All **3,403 previously tracked files** match their pre-study Git blobs byte for byte. This does not claim an independent second training implementation or exact expectations from finite probes. [Verification results](results/verification_final.json).

Two preflight bookkeeping corrections are preserved rather than hidden. Attempt 01 halted because an obsolete inherited `scores` trace remained NaN; its model updates had zero candidate-commit discrepancy. The unused field was removed. Attempt 02 completed eight trajectories but failed to save NumPy Boolean assessment checks as JSON; the checks were converted to built-in Booleans. Both fixes received regression tests, source/protocol relocks and archived logs/checkpoints. The final preflight repeated the same settings, with no outcome-based tuning. No reporting trajectory was run before the successful preflight.

## Literature, interpretation and recommendation

The literature review preceded implementation. GEM and MER establish memory/gradient methods for reducing interference; MIR establishes prospective updates for finding damaged memories; task-affinity grouping and modular routing establish related assignment ideas. The publisher abstract of the ECCV 2026 paper [Interference-Aware Continual Vision–Language Learning via Instance-Level Expert Routing](https://link.springer.com/chapter/10.1007/978-3-032-37450-9_37) is particularly close: it explicitly estimates interference and uses it for expert routing. Its subscription-only full text was not read. Exact duplication therefore cannot be ruled out, and “first interference-aware expert routing” is not a defensible novelty claim. See the primary-source [literature comparison](LITERATURE.md).

The finite-update, task-average population-minimum objective and this controlled comparison may be a specific distinction, but publication novelty is unestablished. Architecturally this is better described as a separate population learning-allocation method developed within the GAUSE investigation. The original affinity and commitment score have no post-prefix influence, so neither the positive damage ablation nor any other result validates them.

**Recommendation:** retain the implementation, diagnostics and finding that protecting other tasks matters relative to pure gain maximization. Stop development of this exact G−D rule as a claimed improvement over matching in the present benchmark. Keep matching as the practical reference here. Do not prioritize a cheaper estimator yet: substantial signal and strong one-step oracle agreement coexist with worse complete-trajectory performance, so merely approximating the same objective more cheaply has no demonstrated accuracy advantage. This is evidence to scrutinize the objective/assignment problem, not proof that estimation is irrelevant or that a perfect estimator could never help.

There is also no evidence here to justify reintroducing affinity, launching M4, extending to control, or making a GAUSE v5 release. A future investigation would need a separately justified question about long-horizon allocation or settings where matching's structural prior is insufficient, plus explicit authorization. No such experiment has been started. This bounded M2 continuation is finished; it neither completes all M1–M6 nor refutes the broader research direction of learning allocation in world models.
