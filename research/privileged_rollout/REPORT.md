# Final privileged allocation diagnostic

The final diagnostic does not rescue the tested one-step gain-minus-damage objective. With fresh, larger assessment samples, the allocator improves modestly over its practical FIFO version, but still has higher pre-update prediction error than ordinary matching in **all six environments**, under both return conditions. It also fails the retention guard against matching. This is evidence against this specific allocation objective and information intervention on this benchmark, not a rejection of all interference-aware learning.

## Intervention and comparison contract

The [locked protocol](PROTOCOL.md) adds exactly **24 privileged trajectories**: six environments, two initializations and two return conditions. The [compatibility manifest](results/baseline_compatibility.json) verifies the 96 reused trajectories from the previous interference study. All configurations, exogenous streams, causal serving rules, initializations, random tapes, metric definitions and common 100-update A checkpoints agree. No controls were retrained.

Every new trajectory copies the archived A checkpoint and then makes 800 new updates. Thus the new experiment executes 19,200 updates, while comparisons describe 900-update trajectories including the unchanged prefix. There are two homogeneous width-16 tanh learners, 448 parameters altogether, SGD learning rate .1, gradient batches of 16, norm clipping at 10, and four labeled tasks in the schedule A/B/C/D/A/B/C/D/A. Tasks form two related pairs; the six environments balance the three possible pairings. A changes only when it first returns in the changed condition. The common EMA server selects a prediction before current targets become available.

The only allocation change is the assessment data. At each decision the privileged sampler supplies **256 fresh noisy labeled examples for every task already encountered**, including the current task. These samples are independent of training, ordinary assessment and final evaluation data. Both candidate updates are evaluated on the same fresh samples before one is committed. Samples are discarded and never used for gradients or replay. The ordinary FIFO, post-update quality measurement and EMA serving remain unchanged.

This requires access to **dormant-task generating distributions**. A practical continual learner usually cannot request fresh labels from inactive tasks. No unseen task, future observation, future target version, family label or advance drift signal is supplied to the allocator. In this generator the sole change is encountered on active A; there is no hidden dormant drift. The privilege therefore improves information about observed task distributions, without making this a deployable baseline.

The objective remains exactly U=G−D: task capability is the minimum of learner losses **after averaging each learner's loss over that task**; G is the current-task capability improvement; D is the sum of positive capability damage to previously seen inactive tasks. Its coefficient is one. Positive inactive-task transfer is ignored. Every round requires one update, even if both utilities are negative. No gate, affinity rule, switching penalty, exploration policy or planner was added.

Fresh samples remain finite. This policy is neither an exact expected-utility optimizer, a globally optimal oracle, a performance ceiling nor a demonstration of computational superiority. The benchmark was already known from the practical study; this is a controlled follow-up, not untouched confirmation.

## Prediction and the locked decision

Primary MSE covers the 800 post-prefix rounds. Acquisition covers B/C/D before any return. Return MSE covers the last five blocks. Lower is better.

| Return condition | Allocator | Primary MSE | Acquisition MSE | Return MSE |
|---|---|---:|---:|---:|
| Unchanged | Matching | .21685 | .37301 | .12316 |
| Unchanged | Memory matching | .24052 | .42631 | .12904 |
| Unchanged | Gain preview | .39643 | .55748 | .29980 |
| Unchanged | Practical G−D | .24242 | .41957 | .13612 |
| Unchanged | Privileged G−D | .23443 | .40332 | .13309 |
| Changed | Matching | .35497 | .37301 | .34414 |
| Changed | Memory matching | .38725 | .42631 | .36381 |
| Changed | Gain preview | .54173 | .55748 | .53228 |
| Changed | Practical G−D | .41560 | .41957 | .41322 |
| Changed | Privileged G−D | .39723 | .40332 | .39358 |

Average the two initializations within each environment, then compute each environment's relative difference. Percentages below are means of these six paired differences, **not ratios of grand means**. Intervals are paired t intervals with five degrees of freedom.

| Privileged versus | Unchanged relative harm and 95% CI | Changed relative harm and 95% CI | Environments improved, unchanged / changed | Full benefit and retention criterion |
|---|---:|---:|---:|---|
| Matching | +8.43% [1.58, 15.28] | +11.77% [2.10, 21.43] | 0/6 / 0/6 | Fails both |
| Memory matching | −0.07% [−14.79, 14.65] | +3.34% [−10.06, 16.73] | 2/6 / 2/6 | Fails both |
| Gain preview | −40.27% [−45.40, −35.14] | −26.36% [−39.21, −13.50] | 6/6 / 6/6 | Passes both |
| Practical G−D | −3.11% [−6.206, −0.0058] | −4.42% [−8.47, −0.37] | 5/6 / 5/6 | Fails both |

The practical-version improvement falls below the predefined 10% meaningful-benefit threshold. Its unchanged interval only just excludes zero; these are unadjusted, small-sample intervals across several comparisons. In the changed condition the privileged method also violates the practical comparator's dormant-retention guard in environment 16002. A favorable prediction difference alone is insufficient.

Against ordinary matching, the alternative 64-resample stratified intervals are +6.10% to +10.77% unchanged and +6.00% to +17.53% changed. These support the direction within these selected environments; with only two environments per grouping they are not a substitute for broader independent replication. Neither prediction noninferiority within +5% nor equivalence within ±5% passes against matching. Comparisons with memory matching remain unresolved rather than equivalent. See [all paired estimates](results/reporting/paired_comparisons.csv) and [exact decisions](results/reporting/decisions.json).

![Cumulative pre-update prediction error](figures/prediction.png)

## Reactivation, retention and recovery

The following frozen evaluation metrics separate the actual server from the best available learner on each task. “Best” is an offline capability measurement unavailable to prediction selection. It is not the mean of per-example best predictions.

| Endpoint | Matching served / best | Practical served / best | Privileged served / best |
|---|---:|---:|---:|
| A after first B block, both conditions | .42725 / .42725 | .50029 / .50029 | .44940 / .44940 |
| Zero-shot unchanged-task returns, unchanged condition | .41204 / .41204 | .42094 / .42094 | .40708 / .40708 |
| Zero-shot unchanged-task returns, changed condition | .71091 / .69946 | .69897 / .68982 | .67942 / .67356 |
| Dormant B/C/D after unchanged A | .31033 / .31033 | .36670 / .36670 | .34037 / .34037 |
| Dormant B/C/D after changed A | .62640 / .61624 | .73995 / .69154 | .70598 / .68971 |
| Final macro loss, unchanged | .21464 / .21464 | .25287 / .25287 | .22797 / .22797 |
| Final macro loss, changed | .46629 / .45864 | .57931 / .53564 | .54232 / .50729 |

Some privileged zero-shot means are favorable. The guard nevertheless checks **every environment** across six served/best endpoints, using allowed deterioration max(.01, 10% of baseline). It fails against ordinary and memory matching in both conditions. For ordinary matching, A-after-B breaches occur in 16002/16003; unchanged-task zero-shot breaches occur in 16004; dormant endpoints breach in 16003/16004 without drift and 16002/16003/16004 with drift. All those endpoints pass against gain-only preview.

The changed-A online MSE over its two return blocks is .66698 privileged versus .68769 practical and .55248 matching. B/C/D returns after drift give .21131, .23025 and .20525 respectively. The six fixed recovery checkpoints on first returning A are retained in [the recovery figure](figures/recovery.png) and [event table](results/reporting/event_metrics.csv); there is no newly selected recovery threshold.

After changed A, privileged dormant served loss exceeds matching by .07958. Of this, .07347 is already a difference in best available capability; .00611 is extra serving loss. The gap therefore cannot be explained primarily as picking the wrong existing specialist. This endpoint decomposition does not identify which earlier update caused the capability difference.

## What better information changed

The complete privileged trajectories yield modest prediction improvements and fewer switches than the practical trajectories. A separate observer also evaluates the practical FIFO rule on **the identical privileged states and identical candidate updates**, without influencing choices. This makes a local estimator comparison possible without confusing it with different model states.

| Phase | FIFO / fresh gain MAE | FIFO / fresh damage MAE | FIFO / fresh agreement with independent-probe utility choice | FIFO versus fresh choice disagreement |
|---|---:|---:|---:|---:|
| Acquisition | .01991 / .01150 | .04035 / .03355 | 88.72% / 92.89% | 9.56% |
| All unchanged returns | .00992 / .00584 | .07698 / .05891 | 98.23% / 98.68% | 1.28% |
| B/C/D after drift | .01325 / .00847 | .07302 / .06039 | 90.61% / 92.69% | 6.42% |
| Changed A | .04759 / .03059 | .07189 / .05878 | 89.83% / 92.54% | 8.13% |

These are equal-run descriptive averages, with balanced environments and initializations, from [same-state diagnostics](../final_reassessment/results/same_state_estimators_aggregate.csv). The independent reference consists of 32 frozen noiseless diagnostic examples per target, not exact expected losses and not the separate final evaluation set. More accurate agreement with that reference is useful evidence, but cannot establish perfect assessment or isolate the relative effects of larger samples, fresh samples and dormant-distribution access.

Damage remains useful: it changes the gain-only recipient on about 34–42% of privileged rounds, and these overrides reduce independently measured damage in roughly 93–99% of cases across phases. The full privileged policy substantially outperforms gain-only preview. Thus the negative matching comparison does not mean interference is imaginary or the damage term does nothing.

## Allocation continuity and objective limitations

Both matching baselines recover the true grouping in 12/12 acquisition runs, counting each initialization/environment once. Practical and privileged G−D recover it in 8/12, and gain-only in 1/12. At the end of unchanged runs, both G−D rules reach 12/12; under drift practical reaches 10/12 and privileged 11/12. Eventual grouping does not undo earlier prediction losses.

The new [offline switching analysis](../final_reassessment/results/switching_aggregate.csv) separates changes within a block from changes when a task returns. Acquisition has .50 within-block flips for matching, 45.92 for practical G−D and 29.58 for privileged G−D over 300 rounds. On changed A, the corresponding counts are 0, 36.92 and 24.83 over 200 rounds. Most switches are within active-task blocks, not merely reasonable reassignment when a dormant task returns.

Better estimates reduce switching, but the privileged method remains much less stable than matching. Stability, grouping, estimate noise and learned states all change together. Existing correlations do **not** establish that switching caused the prediction gap. No switching intervention was run. Derivations, counterexamples, association tables and the role of matching's balance prior appear in [the mathematical reassessment](../final_reassessment/MATHEMATICS.md).

On the privileged trajectories, 40–46% of candidate assessments assign zero population gain despite an individual learner improving. Both estimated utilities are negative on 40–62% of decisions. Ignoring positive transfer changes the independent-probe utility winner versus the all-observed-task loss-reduction winner on about 1–14% of decisions, depending on phase. These reveal real properties of the objective; none identifies a complete causal explanation of its accumulated disadvantage.

## Compute and information requirements

All arms have 448 parameters, 900 conceptual committed updates and 18,320 persistent numeric bytes, including the common assessment-memory allowance. The privileged method additionally holds up to 106,496 bytes of fresh assessment arrays per decision, besides prediction/candidate temporaries.

| Allocator | Native step plus sample generation CPU seconds per trajectory | Learner-example forwards | Gradient evaluations | Total observed examples |
|---|---:|---:|---:|---:|
| Matching | .15279 | 43,200 | 900 | 28,800 |
| Memory matching | .25726 | 203,200 | 900 | 28,800 |
| Gain preview | .32490 | 350,400 | 1,700 | 28,800 |
| Practical G−D | .32989 | 350,400 | 1,700 | 28,800 |
| Privileged G−D | .66395 | 3,012,800 | 1,700 | 771,200 |

The privileged total includes **742,400 additional labeled observations** per trajectory, 77,209,600 cumulative array bytes generated and discarded. It uses about 8.60 times the practical rule's native forward examples and 26.78 times its total observation count. CPU includes .13460 seconds of sample generation; the native step itself averages .52934 seconds. These are small-model measurements on this machine, not cross-hardware efficiency claims.

The observer costs another .62988 CPU seconds per privileged conceptual trajectory, compared with .45994 practical and .57633 matching. Those observers have different counterfactual workloads; they are research instrumentation, not deployment costs. Checkpoint evaluation adds 138,240 forward examples and 432 diagnostic gradients per conceptual trajectory, of which 122,880 and 384 are newly executed after the reused prefix. [Resources](../final_reassessment/results/resources.csv), raw summaries and the [run manifest](results/reporting/manifest.json) retain separate accounts.

The 24 new workers used **45.819 summed CPU seconds** and 23.370 seconds of runner wall time on two CPU workers, with one numerical thread each. Including the conservative prior-stage charge, the experiment ledger is **555.791 seconds of the 7,200-second ceiling**, with no unresolved reservations. Tests, offline verification and document analysis are separately identified rather than presented as training. No GPU, robot data or cloud service was needed.

## Verification and conclusion

All **171 combined tests** passed, including 13 new sampler/intervention tests. Offline verification reconstructed 21,600 conceptual rounds, 19,200 new choices and fresh-batch digests, all 1,296 frozen evaluation matrices, and 960 saved-weight assessment states. Condition pairs are numerically identical before drift, except timing fields. All 4,316 previously tracked files remain byte-identical. An independent statistical audit reconstructed all 256 comparison rows, 64 stratified resamples and decision gates. See [verification](results/verification_final.json) and [statistical audit](results/statistics_verification.json).

Better assessment information improves this objective modestly, while matching retains a clear advantage under the locked criteria. The remaining gap is evidence that estimator development alone is not a justified next step here. The full research conclusion and publication assessment are in [the consolidated report](../final_reassessment/REPORT.md). The authorized experiment sequence ends here.
