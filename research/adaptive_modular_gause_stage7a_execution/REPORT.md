# Stage 7A completed report: fine-grained and shared modular continual learning

**Completed 30 November 2026: 288/288 reporting trajectories, all required verification passed. No full prespecified overall-benefit criterion passed.** Fine-grained composition C produced modest prediction gains against the routing-matched whole-expert control and favorable A1 retention levels, but failed the comprehensive retention guards. Mandatory shared architecture D produced useful shared contributions but did not outperform C. This is substantive implemented architecture evidence, not a validated superior GAUSE algorithm or a novelty claim.

[Approval](USER_APPROVAL.md), [approved v1 protocol](../adaptive_modular_gause_stage7a/PROTOCOL.md), [source lock](configs/source_lock.json), [verification](verification/final_checks.json), [interval/decision audit](verification/intervals_and_decisions.json), [raw reporting runs](results/reporting), [statistics](analysis/statistics.json), [all guard failures](analysis/guard_failures.csv), [resources](RESOURCES.md), [reproduction](REPRODUCE.md), [recommendation](RECOMMENDATION.md).

## What was implemented and tested

A is a width-32 monolith; B is two width-16 experts with preserved balanced matching; C is four width-8 modules with two outputs composed; D is one width-8 shared module plus one of three width-8 routed modules; E preserves nonempty matching; F uses two width-16 experts and the same new version-indexed selector as C/D. Every arm stores 448 expert parameters, zero learned gate/head weights, and exactly 14,336 evidence/manager bytes. All 115 stored observation slots remain available.

C/D implement actual additive forward functions and complete-loss joint updates. Initialization splits the existing two width-16 streams; A has its approved fixed gain. Prediction activation occurs before current feedback; learning-path selection uses only the permitted quality EMA; historical A-GEM differentiates complete old routes on the blocks allowed to change. No learned/noisy gate, load-balancing loss, GEM modification, EMA/affinity sweep, migration or new benchmark was introduced. [Implemented components and accounting](IMPLEMENTATION.md).

These are adaptations of DeepSeekMoE's fine segmentation/shared-expert principles, sparse conditional computation, multiple-expert composition and explicit routing/utilization accounting. They are not reproductions of the original LLMs or their learned routers. [Mechanism-specific primary-source map](../adaptive_modular_gause_stage7a/LITERATURE_MECHANISMS.md).

The exact recurring synthetic calibration benchmark, noise, observed parent/version tokens and schedule A0,B,C,D,A1,B,A0,C,D,A1,A0,B were preserved. Each trajectory has 1,200 updates; primary causal prediction excludes the initial 100-update A0 acquisition. Six architectures × two rules × twelve fresh environments × two paired initializations gives 288 reporting trajectories. Environment seeds are 413001–413012 and initialization seeds 419001/419002, selected by the prospective exclusion audit without generated reporting performance.

Inference averages the two initializations first and treats twelve environments as independent units. One eighteen-test Holm family and all twenty retained endpoints remain unchanged. Prediction benefit requires ≥10% mean relative improvement, uncertainty/multiplicity/direction checks and every guard in every environment. The prespecified D/E retention-led alternative requires both served and available A1 improvements, 5% prediction noninferiority and all guards. A failed gate is not equivalence or a universal impossibility result.

## All architectures

The table gives mean losses across environments after paired-initialization averaging. CPU includes the complete diagnostic/artifact pipeline; it is not isolated learner-only CPU. Available A1 loss is the minimum over allowed complete paths, whose counts differ between architectures.

| Architecture | Prediction MSE SGD | Prediction MSE A-GEM | A1 before return, best SGD | A1 before return, best A-GEM | CPU/run SGD | CPU/run A-GEM |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.336189 | 0.340258 | 0.796927 | 0.634421 | 1.832 s | 2.005 s |
| B | 0.361166 | 0.379136 | 0.624850 | 0.613811 | 2.009 s | 2.126 s |
| C | 0.297266 | 0.294405 | 0.496416 | 0.476130 | 2.547 s | 2.735 s |
| D | 0.312727 | 0.310383 | 0.603913 | 0.554479 | 2.480 s | 2.716 s |
| E | 0.303405 | 0.302038 | 0.689879 | 0.694775 | 2.143 s | 2.209 s |
| F | 0.310402 | 0.305079 | 0.696782 | 0.690492 | 1.933 s | 2.056 s |

C has the lowest descriptive mean causal prediction MSE under both update rules. The strong whole-expert E/F controls narrow the incremental gains substantially compared with balanced B. A and unplanned pairwise contrasts remain descriptive, not alternative primary successes selected after outcomes.

## Prespecified prediction comparisons

Negative change favors the candidate. Each contrast has 240 environment/endpoint guards. All twelve full prediction-led criteria fail, even where the prediction reduction itself is large and statistically supported.

| Contrast | Rule | Relative prediction change | Ordinary paired 95% CI | Holm p | Improving environments | Environments failing ≥1 guard | Failed endpoint rows | Full prediction-led success |
|---|---|---:|---|---:|---:|---:|---:|---|
| C/F | sgd | -4.15% | [-6.94%, -1.36%] | 0.0819 | 11/12 | 10/12 | 28/240 | Fail |
| D/C | sgd | +5.37% | [+1.35%, +9.39%] | 0.134 | 4/12 | 12/12 | 146/240 | Fail |
| C/B | sgd | -17.72% | [-19.74%, -15.69%] | 1.35e-08 | 12/12 | 6/12 | 13/240 | Fail |
| D/B | sgd | -13.43% | [-15.79%, -11.06%] | 1.15e-06 | 12/12 | 11/12 | 33/240 | Fail |
| C/E | sgd | -2.02% | [-4.27%, +0.22%] | 0.198 | 9/12 | 11/12 | 40/240 | Fail |
| D/E | sgd | +3.10% | [+0.13%, +6.08%] | 0.198 | 3/12 | 11/12 | 94/240 | Fail |
| C/F | agem | -3.49% | [-5.05%, -1.92%] | 0.00657 | 12/12 | 10/12 | 33/240 | Fail |
| D/C | agem | +5.58% | [+2.44%, +8.71%] | 0.0289 | 1/12 | 12/12 | 139/240 | Fail |
| C/B | agem | -22.33% | [-24.29%, -20.36%] | 8.62e-10 | 12/12 | 9/12 | 21/240 | Fail |
| D/B | agem | -18.07% | [-20.39%, -15.74%] | 4.5e-08 | 12/12 | 9/12 | 54/240 | Fail |
| C/E | agem | -2.52% | [-4.60%, -0.45%] | 0.168 | 11/12 | 10/12 | 43/240 | Fail |
| D/E | agem | +2.83% | [+0.27%, +5.38%] | 0.198 | 3/12 | 11/12 | 99/240 | Fail |

![Prediction comparisons with ordinary paired 95% intervals](figures/prediction_comparisons.png)

The dotted line marks the 10% mean benefit threshold. All points use the failure color because none passes the full prediction-plus-retention gate. Ordinary 95% intervals are descriptive displays; the table gives Holm-adjusted tests, and [tests.csv](analysis/tests.csv) also contains conservative simultaneous intervals.

**Fine segmentation:** C/F improves prediction by 4.15% with SGD and 3.49% with A-GEM. The A-GEM effect survives Holm correction (p=0.00657), while SGD does not (p=0.0819). Neither reaches 10%, and both fail guards in 10/12 environments. This is evidence for a modest prediction effect under A-GEM on this benchmark, not a qualified overall architecture win.

**Shared architecture:** D/C worsens prediction by 5.37% with SGD and 5.58% with A-GEM. The A-GEM difference survives Holm correction (p=0.0289); both comparisons fail retention guards in all twelve environments. D/C changes both mandatory sharing and route count (three versus six), so the result does not isolate sharing's causal effect. No meaningful positive D/C result was obtained to motivate the conditionally suggested later topology ablation.

**Established references:** C/B and D/B have strong prediction improvements, but their retention guards fail. Against nonempty E, C's modest mean prediction advantages do not survive the full primary gate or Holm correction, while D has worse mean prediction. Large gains against B cannot be presented as the incremental effect of fine segmentation under a common router.

## Retention-led comparison and specific harms

| D/E retention-led component | Rule | Mean change | Ordinary interval / upper bound | Holm p | Component pass |
|---|---|---:|---|---:|---|
| A1_before_return | sgd | -11.22% | [-21.63%, -0.80%] | 0.198 | Fail |
| A1_before_return_best | sgd | -12.60% | [-22.90%, -2.29%] | 0.168 | Fail |
| Prediction noninferiority (5% margin) | sgd | +3.10% | one-sided upper 5.53% | 0.198 | Fail |
| A1_before_return | agem | -16.87% | [-29.75%, -3.98%] | 0.134 | Fail |
| A1_before_return_best | agem | -20.74% | [-32.14%, -9.34%] | 0.0269 | Pass |
| Prediction noninferiority (5% margin) | agem | +2.83% | one-sided upper 4.91% | 0.198 | Fail |

D/E fails the full retention-led criterion under both rules, with at least one guard failure in 11/12 environments under each. A positive result remains: **D with A-GEM improves population-best A1 before recurrence by 20.74%**, passing that individual benefit test (Holm p=0.0269). Its served-A1 test does not pass Holm correction, and prediction noninferiority is not established after correction. The A-GEM ordinary one-sided prediction bound is below 5%, but that alone does not satisfy the approved multiplicity-adjusted criterion.

C's retention results are not uniformly worse. With A-GEM, mean A1-before-return served/best MSE is **0.478629/0.476130**, versus F's **0.690492/0.690492**. However, A0 before its first recurrence is **0.306641/0.281617** for C versus **0.245831/0.245831** for F. The corresponding served A0 guard fails in 7/12 environments, and the best-path guard in 5/12. These are descriptive endpoint levels, not a post-hoc C/F retention-led primary criterion.

Against E, C with A-GEM fails that same served A0 guard in 7/12 environments and B/C/D pre-return guards in several environments. D/E's A-GEM failures are broader: B/C/D-after-A1 and B/C/D-before-return served guards each fail in 8/12 environments. Every failure and magnitude is retained in [guard_failures.csv](analysis/guard_failures.csv); all passing and failing rows are in [guards.csv](analysis/guards.csv). B/C/D individual acquisition/final values and per-visit curves remain available in [runs.csv](analysis/runs.csv) and [version_curves.csv](analysis/version_curves.csv).

![A1 acquisition, pre-recurrence and final available performance](figures/a1_acquisition_retention.png)

These bars are descriptive means of complete-path population-best loss. Acquisition and retained levels are shown separately so a smaller forgetting gap is not mistaken for stronger acquisition. Route-set cardinality affects the oracle minimum. C's favorable A1 levels do not cancel failures on other required old capabilities.

## Reuse, retrieval and interference

The removal diagnostics show **useful multi-capability contributions**, not merely frequent activation. D's shared module is useful for at least two distinct parents at the final served routes in all 24 A-GEM trajectories, averaging 3.29 useful parents. Under SGD it meets that condition in 23/24. Yet the overall shared system does not pass its comparative criteria. Useful sharing is therefore present without establishing system-level superiority or independent redundancy.

C also develops useful contributions across multiple parents. At final A-GEM served routes, 59/96 module–trajectory records meet the fixed multi-parent usefulness threshold; this descriptive fraction is 61.5%. Corresponding D records are 47/96 (49.0%), including its mandatory shared block. These are correlated modules/trajectories, not 96 independent inferential units. Neither removal sensitivity nor usage identifies a hidden semantic component.

A-GEM post-prefix training-opportunity fractions for C's four blocks average approximately **71.9%, 67.5%, 36.3%, 24.4%**; for D they are **100%, 66.8%, 20.3%, 12.9%**. The two contributions per update explain totals of 200%. D's shared activation is forced by topology; it is not evidence of emergent specialization. [Full opportunities, actual changes and serving usage](analysis/utilization.csv), [route usage](analysis/route_usage.csv), [removal/reuse summaries](analysis/reuse.csv).

During A1's dormant window, descriptive A-GEM independent-probe conflict fractions are 46.67% for C and 51.98% for D. Sampled individual conflict fractions remain about 42% in both; satisfying an aggregate half-space does not protect each historical capability. Overlap membership differs: C overlaps A1's stored path on a mean 37.92/40 sampled update observations, D on all 40. These are each system's own trajectories, not a matched-state causal projection comparison. [Denominator definitions](DIAGNOSTICS.md), [interference summaries](analysis/interference.csv).

The frozen-update diagnostic also cautions against blaming every D failure on its shared block. For dormant A1 under A-GEM, D's mean shared-block-only loss change is approximately **−0.000169**, routed-block-only change **+0.000372**, and interaction **+0.000173**. The mean joint change is approximately +0.000376. Thus shared updates help on average in this particular window while routed changes and interactions offset them. These local frozen-state effects do not prove a long-run mechanism or describe all capabilities/windows. Both positive transfer and positive damage are reported separately in the raw diagnostics.

## Resource trade-offs

C's measured full-pipeline CPU is approximately **33.0% higher than F's with A-GEM**, and 31.7% higher with SGD. Against E, the A-GEM overhead is 23.8%. Those measurements include diagnostic evaluation, checkpoint compression and extra route-loss work; they cannot be quoted as learner-only or deployment latency measurements.

C/F have identical current-backward unit-example counts (307,200 per trajectory). C with A-GEM actually has fewer mean historical-backward unit-examples (169,569 versus F's 215,754), while it scores 57,600 complete quality-path examples versus 19,200. All-module quality-forward unit-examples are 307,200 in both. Higher full-pipeline CPU therefore cannot be inferred from a single backward or active-parameter count, and exact CPU attribution was not isolated. Sparse prediction is not reduced total learning/scoring computation.

![Measured pipeline costs, learner backward work and useful module contributions](figures/resources_and_contribution.png)

[RESOURCES.md](RESOURCES.md) gives the charged ledger, preflight gate, exact persistent/scratch state, process-RSS limitations, counts and artifact sizes. The local study fits the approved 7,200-CPU-second ceiling. Equal weights and evidence remain controlled resource axes; equal FLOPs, hardware utilization or LLM-scale throughput are not established.

## Verification and limitations

Fifteen tests pass. Four B/E comparisons match every preserved baseline learning step, including parameter bytes, EMA, serving, ownership, replay and audit-buffer behavior. Twelve checkpoint continuations reproduce exactly; composed acquisition-prefix functions match within the stated tolerance, without claiming identical modular parameter bytes. NumPy allocation tracing is validated; the largest measured step scratch upper bound is 45,121 bytes versus a 65,536-byte limit. Initialization and assessment checks also pass.

Independent verification covers 288 reporting runs, **41,472 regular/recovery snapshots**, **34,560 saved gradient/update states**, all eighteen tests and all 2,880 guard rows. The interval/decision publication audit additionally validates every uncertainty display and success flag. Its source was added after reporting strictly as a read-only audit; it adds no test family or inference criterion and leaves all prospectively locked source unchanged. All 12,233 previously tracked files are preserved, with the previous root README archived byte-for-byte.

The study uses one small synthetic supervised benchmark with explicit observed context/version tokens, one fixed task order and two paired initialization streams. Its initial A0 phase and reusable generator structure condition the conclusions. It is not task-free continual learning, real-data validation, a world model or a control experiment. Population-best values depend on allowed path counts. Diagnostic trajectories and checkpoints are not independent replications. No learned router or theorem from the cited MoE papers is claimed to transfer automatically.

The completed study supports retaining C as a useful experimental architecture with a modest measured signal and unresolved retention/resource trade-offs. It does not validate a superior algorithm or the dedicated shared design as the next default. [Final recommendation and stopping boundary](RECOMMENDATION.md).
