# Assignment discovery versus continued adaptation: completed findings

**Recommendation: use the simpler matching/discovery architecture as the next working reference, and reconsider the present V4 commitment score.** This study does not establish a GAUSE-specific discovery advantage or a reliable benefit from continuing its competition after discovery. It also does not establish that freezing GAUSE is universally safe. The most informative finding is a concrete allocation failure when the first two arriving tasks are related.

All **120 reporting trajectories** and **10 profiling trajectories** are complete. **115 tests pass**. All **1,654 files** from the previous published commit remain byte-identical. No other sweep, serving intervention, downstream application, cloud/GPU job or new GAUSE release was started.

## What the experiment isolates

Six fresh environments cover the three possible unlabeled task pairings equally, selected by a metadata-only procedure before model performance was measured. Each environment has two initializations, unchanged/changed returns and five arms. All use the prior homogeneous tanh learners, 448 trainable parameters, 900 updates, fixed learning rate .1, V4 lambda 1.5 and matching cost .03. The [locked protocol](PROTOCOL.md) records the generator, feedback contract, extraction rules and statistical margins.

The fifth arm was useful: frozen matching completes the discovery-method × continuation-policy comparison. For each parent, the continuous and frozen branches start from the **same model parameters, affinities, serving estimates, histories, counters and random tapes at update 400**. Verification confirms 48 byte-identical branch pairs. Changed and unchanged conditions also have identical pre-change states in all 24 parent/environment/initialization comparisons.

GAUSE's frozen map uses the dominant recipient in the final 50 updates of each task's first block, breaking ties by the most recent tied recipient. Unbalanced maps are retained. Matching freezes its existing balanced ownership map. This difference is deliberate: matching has an explicit ownership state, whereas GAUSE needs an extraction rule. Neural weights and the causal EMA server continue learning. Frozen GAUSE also keeps EG updates as a shadow state; only their ability to change training assignment is removed.

Thus a continuous-versus-frozen comparison isolates a continuation-policy intervention conditional on the same discovery history. Comparing frozen GAUSE with frozen matching compares entire discovery-and-training strategies: it does **not** hold their acquired weights fixed and isolate only the map. The primary endpoint is served prediction MSE after update 400, not a score diluted by the shared acquisition prefix.

## Primary prediction results

Lower MSE is better. Means average the two initializations within each of six equally weighted environments.

| Arm | Unchanged: all rounds | Unchanged: after branch | Changed: all rounds | Changed: after branch |
|---|---:|---:|---:|---:|
| Development-selected fixed | .41466 | .27757 | .47633 | .38858 |
| Adaptive matching | **.26762** | **.11421** | **.37452** | **.30663** |
| Continuous V4-derived GAUSE | .32582 | .18796 | .41944 | .35647 |
| GAUSE discovery, then frozen | .31907 | .17581 | .40667 | .33349 |
| Matching discovery, then frozen | **.26762** | **.11421** | **.37452** | **.30663** |

![Post-branch cumulative prediction error](figures/prediction.png)

Matching and frozen matching overlap exactly because their complete recorded learning trajectories are identical in **all 24 reporting pairs**. The continuous matching policy never changes its declared map after acquisition. This is observed trajectory identity on these streams, stronger than a nonsignificant difference, but not a claim that matching can never benefit from later adaptation elsewhere.

Continuous GAUSE has worse aggregate post-branch error than frozen GAUSE in both conditions. However, averaging an error ratio across environments differs from taking a ratio of aggregate errors. The protocol uses the former: d_e = (candidate MSE − baseline MSE)/baseline MSE, then averages the six d_e values.

| Candidate versus baseline | Return | Mean relative harm | 95% paired t interval |
|---|---|---:|---|
| Continuous GAUSE vs frozen GAUSE | Unchanged | +15.4% | [−35.4%, +66.2%] |
| Continuous GAUSE vs frozen GAUSE | Changed | +8.6% | [−5.1%, +22.4%] |
| Frozen GAUSE vs frozen matching | Unchanged | +51.2% | [−34.4%, +136.8%] |
| Frozen GAUSE vs frozen matching | Changed | +9.3% | [−4.0%, +22.5%] |

These intervals are broad. The result supplies no reliable benefit for continuing GAUSE, but is not proof that continuation is always harmful or equivalent to freezing. Frozen GAUSE fails the ±5% prediction-equivalence screen and the full protection/noninferiority screen. It helps some environments and harms others: continuous GAUSE is 112.6% worse than frozen in unchanged environment 12004, but 21.1% better in unchanged environment 12010. Averaging these does not remove the underlying failure cases.

All six paired effects and group means are in [paired_comparisons.csv](results/reporting/paired_comparisons.csv) and [aggregate.csv](results/reporting/aggregate.csv). The [interaction contrast](results/reporting/interaction.csv) is +.01215 unchanged, 95% interval [−.06436,+.08866], and +.02298 changed, [−.01581,+.06177]. Because matching's branches are identical, this interaction reduces to the absolute continuous-minus-frozen GAUSE effect.

![Paired environment effects](figures/paired_effects.png)

The stratified bootstrap conditions on the three balanced grouping strata and uses only two environments within each stratum. It can be much narrower than the paired t interval across six environments. For example, frozen matching versus frozen GAUSE on unchanged post-branch error has a stratified interval [−26.1%,−15.1%] but a paired t interval [−52.6%,+11.4%]. Both are reported; the predefined t-based criteria are retained. Six environments and multiple comparisons do not support precise general superiority claims.

## Discovery, grouping and the newly exposed failure

At the branch point, matching discovers the intended family grouping in **12/12 acquisition trajectories** (six environments × two initializations). GAUSE does so in **8/12**. All four GAUSE failures are unbalanced 3/1 maps in the two **AB | CD** environments, where A and B are related and arrive consecutively. No map was repaired using family knowledge. The selected fixed map matches 4/12 trajectories because its pairing is correct in one of the three balanced strata.

| Hidden grouping | Environments | Matching grouped | GAUSE grouped |
|---|---|---:|---:|
| AD / BC | 12001, 12003 | 4/4 | 4/4 |
| AC / BD | 12002, 12004 | 4/4 | 4/4 |
| AB / CD | 12007, 12010 | 4/4 | 0/4 |

![Discovery maps by environment](figures/discovery_grouping.png)

The earlier three-environment neural screen covered AD/BC twice and AC/BD once; it did not include AB/CD. This independently specified balanced follow-up therefore exposes a grouping/arrival-order configuration absent from that small earlier sample. It does not prove that balancing alone caused the change in aggregate rankings: environment and initialization seeds also changed.

Continuous GAUSE ends with correct family grouping in 9/12 unchanged trajectories, versus its 8/12 frozen starts. Thus later reassignment sometimes repairs poor discovery. Under changed A it ends at 5/12, whereas matching retains its original grouping. After A's projection rotates, family grouping is only a coarse descriptor: two tasks can retain the same family label while becoming less compatible in their projection direction.

### Post-hoc local diagnostic: why the second task is rejected

This explanation was added after inspecting the outcomes. It uses saved states and scores, not new training or a changed success criterion.

The allocation score for learner i on task B is

$$
S_i(B)=q_i(B)+\lambda\alpha_{iB}-\lambda(\max_r\alpha_{ir}-\alpha_{iB})
      =q_i(B)+2\lambda\alpha_{iB}-\lambda\max_r\alpha_{ir}.
$$

Here q is current pre-update quality, between zero and one; alpha is the learner's normalized task affinity. After the first A block, the A-trained learner's affinity to A exceeds **.999999998** in every GAUSE acquisition run. Its affinity to B is near zero. At the locked lambda 1.5, its B score is approximately

$$
S_{\text{A-trained}}(B)\approx q(B)-1.5\leq-.5.
$$

The unused learner still has nearly uniform affinities. With alpha approximately 1/4 on every task, its penalty term is nearly zero and its score is approximately q(B)+.375, which is positive. The rule consequently sends the new task to the other learner even when the existing learner predicts it better.

At the first B update, GAUSE chooses a different learner from A in **all 12** acquisition trajectories. In all four AB/CD trajectories, the A-trained learner has the better current B prediction, but the commitment score overrides that advantage. Matching instead reuses that learner in those four cases. For example, in environment 12007, initialization 4201, the A-trained learner's quality is .800 versus .590, but its GAUSE score is −.700 versus +.987.

The [first-B diagnostic table](results/reporting/first_B_posthoc_diagnostic.csv) retains both qualities, both scores, affinities and diagnostic gradient alignment. This is a specific observed decision failure and a plausible explanation for the missed grouping. It is not a dedicated ablation proving how much of the final performance difference that single decision causes. It also involves both the M2 score and the concentration produced by M4; their separate causal contributions have not been isolated.

## Retention: unavailable capability versus serving error

The primary online score mainly measures the active task. The protected dormant-task probes expose a different issue. After the first returning-A block, mean B/C/D probe losses are:

| Arm | Unchanged: served | Unchanged: best available | Changed: served | Changed: best available |
|---|---:|---:|---:|---:|
| Selected fixed | .85802 | .66504 | .96338 | .86741 |
| Matching / frozen matching | **.31354** | **.31354** | **.75218** | **.70350** |
| Continuous GAUSE | .69241 | .54877 | .98825 | .93443 |
| Frozen GAUSE | .57381 | .48931 | .88083 | .79903 |

For each task, served loss equals offline best-learner loss plus the serving gap. The offline minimum uses held-out targets and is an evaluator-only diagnostic, not an available causal router.

After changed A, continuous versus frozen GAUSE has a served deficit of **.10742**. Best-available loss accounts for **+.13540**, partially offset by **−.02798** from a smaller serving gap in the continuous arm. Thus this aggregate retention deficit remains even when an evaluator chooses the best learner; stale serving does not explain it away. In the unchanged condition, the .11859 served deficit splits approximately evenly between worse best-available capability (.05946) and a larger serving gap (.05913).

![Dormant retention decomposition](figures/retention_decomposition.png)

These aggregate differences do not satisfy the predefined clear-protection screen for freezing GAUSE: paired intervals include zero, and some environments lose protection under freezing. In changed runs, freezing harms protected zero-shot performance in environments 12002 and 12010, and post-A dormant performance in 12010. Continuing harms several other environments. This is a tradeoff, not a demonstrated universally safer frozen policy.

Frozen matching is prediction-noninferior to frozen GAUSE under the 5% one-sided screen in both conditions. It nevertheless fails the **combined** protection/noninferiority requirement because unchanged-task zero-shot loss in environment 12003 exceeds the allowed harm tolerance in the unchanged condition. Its average strength is a reason to make it the next reference architecture, not a certificate of uniform dominance.

## Recovery, transfer and switching

The [recovery curves](figures/recovery.png) retain the first returning A at 0/1/5/20/50/100 updates; every task's return events and both original/changed-A targets are in the raw competence matrices. A new target's initial error is not interpreted as forgetting its old target.

GAUSE averages 5.08 actual task-recipient switches after the branch in unchanged runs and 11.33 in changed runs. Frozen GAUSE has none. Matching has no post-branch declared-map changes. Its .083 average last-recipient change per run reflects one acquisition-time map reassignment becoming active when that task next returns; frozen matching has exactly the same change. It is not evidence of an additional post-branch matching decision.

The local dormant damage/transfer sums provide supporting, not independent, evidence:

| Return | Arm | Positive loss changes: damage | Negative loss changes: transfer |
|---|---|---:|---:|
| Unchanged | Matching / frozen matching | 6.79 | 5.54 |
| Unchanged | Continuous GAUSE | 15.82 | 13.76 |
| Unchanged | Frozen GAUSE | 17.05 | 15.09 |
| Changed | Matching / frozen matching | 20.51 | 15.55 |
| Changed | Continuous GAUSE | 26.24 | 21.20 |
| Changed | Frozen GAUSE | 26.01 | 21.46 |

More transfer in this table is not automatically better: it can reflect repeated damage and relearning along a less stable path. Freezing GAUSE does not uniformly reduce local damage, even when its final average dormant loss is lower. The [gradient table](results/reporting/gradient_alignment.csv) and full before/after diagnostic traces support finer investigation; task-gradient signs are not sufficient to explain the entire trajectory.

## Locked decision outcomes

- **Continued GAUSE justified:** no. It fails the required post-branch benefit and protection gates.
- **GAUSE-specific discovery advantage:** no. Frozen GAUSE does not improve on frozen matching under the locked criteria.
- **Frozen GAUSE safely replaces continuous GAUSE:** not established. Its prediction-equivalence test and joint protection/noninferiority screen fail, despite better aggregate errors.
- **Matching needs continued reassignment here:** no observed benefit; continuous/frozen trajectories are exactly identical. The practical-equivalence screen also passes for this pair.
- **Matching uniformly dominates frozen GAUSE:** not established. Prediction noninferiority passes, but one environment's protected endpoint blocks the joint claim.
- **A broader mechanism sweep is warranted:** no. These findings support a more focused problem definition instead.

The exact condition-wise gates and exceptions are retained in [decisions.json](results/reporting/decisions.json). Criteria were not relaxed after observing these results.

## Resources, verification and limitations

Profiling used **8.89 worker CPU-seconds**; reporting used **99.65**, totaling **108.54 CPU-seconds (1.81 CPU-minutes)**. Reporting wall time was **51.76 seconds** with two one-thread workers. Tests, analysis, parent-process overhead and publication are separate from these experimental times. No unresolved dispatch reservations remain. Peak observed reporting-worker RSS was **80,838,656 bytes**, about 77.1 MiB.

Each conceptual trajectory has 900 updates. Sharing discovery prefixes physically reduces reporting execution from 108,000 conceptual updates to **88,800 unique updates**, without changing any arm's learning opportunity. Parameters consume 3,584 bytes; numeric model/allocator state is 3,888 bytes, plus a conservatively charged 32-byte frozen-map copy where applicable, below the 4,000-byte allowance. All arms retain the same scoring, quality-assessment and probe schedules; operation proxies and actual tail/prefix CPU costs are in the per-run resources. No gradients were clipped.

All 6,480 frozen evaluation events, 120 complete traces and final checkpoints, 48 parent prefixes and 96 copied branch starts are retained. Verification checks hashes, exact prefix identity, all frozen recipients, recomputed metrics, causal served losses, normalized affinities, matching trajectory identity and preservation of every file in the previous commit. Tests check continuation against the untouched implementation, resume, seed behavior, label permutation and diagnostic noninterference. See [verification](VERIFICATION.md).

Limits include six independent environments, two initializations, only two family types, supplied task labels, a fixed arrival order, one drift pattern, one width and no replay. Matching's balanced-assignment constraint aligns with this generator's two equally sized families; it supplies no hidden family identities, but is a favorable structural prior whose usefulness in uneven families is untested. GAUSE's last-50 extraction and matching's explicit-map extraction differ. Best-learner probe selection can be optimistic. The frozen GAUSE arm keeps EG as a shadow process to isolate assignment, so these timings do not demonstrate speed gains from removing affinity machinery. The strict per-environment protection screen and the fragile uncertainty estimates warrant careful qualification.

## Recommendation and stopping boundary

Reframe the immediate research question around **discovering compatible task groups and deciding when reassignment is worth its interference cost**. Use simple balanced matching, with its frozen counterpart, as the working reference. This preserves the meaningful learning-allocation problem while dropping the assumption that the original competitive score must be retained.

If another small study is approved, prioritize a **targeted M2 investigation of the commitment score's failure to reuse a competent learner on a related task**, with matching as a serious comparator and acquisition states controlled where possible. The saved first-B states give a precise case to explain before proposing new machinery. An M4 affinity ablation could subsequently separate concentration from score design; this result does not yet identify which change would repair the full trajectory. Do not launch a broad affinity search merely to recover a positive GAUSE result.

A serving-only investigation is lower priority for this particular homogeneous failure: the post-drift gap largely remains in best-available capability. Serving diagnostics should stay in every future comparison. There is no evidence here to proceed directly to world models, pendulum control, a full M1–M6 sweep or GAUSE v5. **No next experiment has been started.**
