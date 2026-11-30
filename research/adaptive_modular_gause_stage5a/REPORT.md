# Stage 5A — Functional expert state feasibility

**Completed 30 November 2026. Recommendation: retain the verified version-aware ledger as research instrumentation, but do not advance this estimator package to an M4 decision-policy experiment. The prospective readiness gate failed.** No allocation, routing, protection or retention-transfer benefit was tested or established. Stage 4B remains unstarted.

This report answers whether a small learning population can causally estimate its current, dormant and version-specific competence within the fixed evidence budget. It is a development feasibility study, not a confirmatory algorithm comparison or a new GAUSE release. The [user directive](USER_STAGE5A_DIRECTIVE.md), [prospective specification](SPECIFICATION.md), [mathematics](MATHEMATICS.md), [storage contract](MEMORY.md), [verification](VERIFICATION.md) and [reproduction guide](REPRODUCE.md) define the scope.

## Design and interpretation

We ran exactly **24 development trajectories**: six fresh environments, two initializations, and adaptive balanced matching with either SGD or historical-recipient A-GEM. Each trajectory has twelve 100-update visits, two width-16 tanh experts, 448 parameters and one committed update per round. Four competence estimators observe the **same weights and decisions**, so their differences concern information quality, not different training policies. Six environments are the replication units; repeated checkpoints and initializations are not independent environments.

The separate synthetic calibration environment uses the frozen Stage 4A.1 equations and sequence A0→B→C→D→A1→B→A0→C→D→A1→A0→B. Explicit context distinguishes A0 and A1 before prediction. This does not prove the relevant function survived or is retrieved. This is neither real sensor validation nor a world-model/control experiment. The original four-task neural benchmark, its completed results and the negative Stage 4A passive-transfer analysis remain unchanged.

A common interface change is explicit: EMA is now updated using **eight separate scoring examples evaluated before the update**, rather than historical current-training-batch losses. The other quality examples supply four discovery and four audit observations. All observers and both update rules share this change. Serving uses the previous version-specific EMA; matching uses the updated EMA, selecting each parent's most recently observed version. Protection and evidence distinguish A0 from A1. Balanced ownership still requires two parent workloads per expert; this prior may fit the new unequal family structure poorly, but changing it was outside scope.

The causal zero reference uses the first 64 scoring targets per version, frozen before declarations. Primary adequacy is half this reference; .25 and .75 were fixed diagnostics. Independent 2,048-example probes label reference states. They never enter the learner or verifier. Near-threshold reference labels have sampling uncertainty: 973/12,000 eligible SGD states and 836/12,000 A-GEM states fall within two evaluator SEs of the primary threshold. These are finite-probe reference labels, not known true risks.

## Primary results

A is historical EMA; B reassesses current weights on eight discovery examples; C uses B's estimate but defers on stale evidence or a mean±2SE interval crossing the threshold; D requires a definite C candidate and agreement from a fresh, once-used eight-example audit block. Mean±2SE is descriptive, not a valid distributional safety certificate.

MAE averages within each environment first. Declaration rates below pool state counts across six equally sampled environments, and display the actual denominators. There are 12,000 eligible expert/version states per update rule; all unobserved states remain in the full confusion tables.

| Foundation | Estimator | Mean loss-estimation error | False / all adequate declarations | Correct / reference-adequate states | Definite declarations / eligible states |
|---|---|---:|---:|---:|---:|
| SGD | A: EMA | .2903 | 2142/5506 = 38.90% | 3364/4143 = 81.20% | 12000/12000 = 100% |
| SGD | B: discovery | .2883 | 1335/4863 = 27.45% | 3528/4143 = 85.16% | 12000/12000 = 100% |
| SGD | C: freshness | .2883 | 301/2373 = 12.68% | 2072/4143 = 50.01% | 3511/12000 = 29.26% |
| SGD | D: audit | .2889 | 4/427 = 0.94% | 423/4143 = 10.21% | 524/12000 = 4.37% |
| A-GEM | A: EMA | .2201 | 1911/5437 = 35.15% | 3526/3982 = 88.55% | 12000/12000 = 100% |
| A-GEM | B: discovery | .2593 | 1609/5000 = 32.18% | 3391/3982 = 85.16% | 12000/12000 = 100% |
| A-GEM | C: freshness | .2593 | 267/2277 = 11.73% | 2010/3982 = 50.48% | 3109/12000 = 25.91% |
| A-GEM | D: audit | .2590 | 5/396 = 1.26% | 391/3982 = 9.82% | 480/12000 = 4.00% |

B and C have identical numerical estimates: C changes declarations, not the point estimate. D's MAE uses audit means when queried and the discovery estimate otherwise, as prospectively specified; [environment tables](results/analysis/estimators_by_environment.csv) also report queried-only audit error. This mixed MAE must not be read as the accuracy of universally available fresh audits.

![Accuracy and detection trade-off](results/analysis/accuracy_coverage.png)

The two failure modes differ. EMA often makes confident-looking adequate declarations about changed models. Reassessment removes much of its signed bias, but eight observations remain noisy. The conservative observers reduce wrong positive declarations by refusing many decisions. D's approximately 1% false-declaration fraction is **not a pass**, because it misses about 90% of independently adequate eligible states.

## Freshness and dormant capabilities

B improves MAE over A in only **3/6 SGD environments and 0/6 A-GEM environments**; the prospectively locked requirement was at least 4/6 under each update rule. Its pooled signed bias is nearly zero (−.00094 SGD, +.00229 A-GEM), versus EMA's −.08793 and −.04458, but low bias does not imply low absolute error.

| Foundation | Active-state MAE: EMA → reassessment | Dormant-state MAE: EMA → reassessment |
|---|---:|---:|
| SGD | .1057 → .2962 | .3487 → .2858 |
| A-GEM | .0978 → .2762 | .2588 → .2540 |

Reassessment is informative for dormant states, especially under SGD, while fresh EMA is substantially better on active states. This pattern is consistent with a trade-off between EMA smoothing and eight-sample reassessment noise; it is not a causal identification of why A-GEM differs. No new hybrid estimator was fitted or tested after observing the pattern.

The heuristic discovery interval contains the independent reference loss in 9,550/12,000 SGD states (79.6%) and 9,823/12,000 A-GEM states (81.9%). These empirical frequencies do not support calling it a 95% interval. Loss is unbounded and the data/model states are reused.

At each primary reassessment, the assessed weights are current, so model-update age is zero. The C comparison there primarily tests observation age and descriptive uncertainty. Separate midpoint diagnostics flag stale cached assessments when parameters or the evidence revision change. They demonstrate ledger invalidation, not improved policy performance. Old data from a known fixed version can still be representative; an age cutoff can discard useful information. The fixed cutoff was not tuned.

![Each environment's estimation error](results/analysis/estimation_error.png)

## Audit availability and the readiness decision

Each audit query jointly checks both experts and consumes one eight-observation capability block. The study completed 1,595 blocks and consumed 1,541: 800 SGD queries and 741 A-GEM queries. Every environment supplied at least twenty queries under each update rule, so the audit process was exercised meaningfully.

Nevertheless, only 800/2,923 SGD candidate checks and 741/2,643 A-GEM candidate checks obtained an audit. No-query counts are 2,123 and 1,902, respectively, reflecting consumed/incomplete or stale blocks. Discovery and audit point decisions disagreed on 262/1,600 audited SGD expert states and 275/1,482 A-GEM states. Deferral also comes from the discovery interval and the requirement that the audit agree; exhaustion alone does not explain D's low detection.

Of consumed blocks, 1,475 could refill within the observed schedule; 66 waits were right-censored at the end. Completed waits ranged from **2 to 502 updates**, with median 2. An active capability usually refreshes quickly, whereas a dormant capability must wait for real same-version observations. No free dormant audit data were created. [Turnover](results/analysis/audit_turnover.csv), [refresh waits](results/analysis/audit_refresh_waits.csv), and [check/query counts](results/analysis/audit_by_environment.csv) retain these distinctions.

The prospective per-environment gate required ≥20 eligible checks, ≥10 reference-adequate states, ≥10 reference-inadequate states, ≥10 adequate declarations, ≤10% false adequate declarations and ≥50% detection. At least four environments and the pooled false-declaration condition had to pass **for each update rule**. All environments had meaningful positive/negative reference states; readiness was not blocked by an absent problem.

| Gate | SGD | A-GEM |
|---|---:|---:|
| B improves MAE over EMA, required ≥4/6 | 3/6 — fail | 0/6 — fail |
| C per-environment declaration gate, required ≥4/6 | 1/6 — fail | 1/6 — fail |
| D per-environment declaration gate, required ≥4/6 | 0/6 — fail | 0/6 — fail |
| ≥20 distinct audit queries, required ≥4/6 | 6/6 — pass | 6/6 — pass |
| Version, storage, leakage, unknown-context and noninterference checks | Pass | Pass |

Only environment 51003 passed C's numerical declaration gate under both rules. The six separate environmental results, not pooled checkpoint counts, determine the decision. The original gates were not relaxed. A/B also passed in zero environments. [Full environment-level results](results/analysis/estimators_by_environment.csv) · [paired comparisons](results/analysis/paired_estimators.csv) · [fixed sensitivities](results/analysis/threshold_sensitivities.csv).

## Version-specific learning and retrieval

A0 and A1 are learned, stored, assessed and protected as separate capabilities. Independent reconstruction checked 276,000 stored-observation appearances against the original generator, timestamps, channel and version; no wrong-version insertion or required-version overwrite was found. This establishes the tested implementation's provenance contract, not reliable competence certification.

Means below average the two initializations and six environments. A0 recurrence pools its two returns; A1 has one return. “Best” is evaluator-only population minimum, not an available oracle router.

| Foundation | Version / visit type | Best loss before learning | Causal served loss before learning | Best loss after 100 updates |
|---|---|---:|---:|---:|
| SGD | A0 returns | .3903 | .3968 | .1184 |
| A-GEM | A0 returns | .3212 | .3272 | .1202 |
| SGD | A1 first appearance | .8046 | .8046 | .3307 |
| A-GEM | A1 first appearance | .7320 | .7457 | .3383 |
| SGD | A1 return | .6264 | .6264 | .2401 |
| A-GEM | A1 return | .6872 | .7095 | .2554 |

The updated version shows substantial within-visit acquisition, yet its population loss rises before recurrence. The A0/A1 outcomes do not establish that A-GEM uniformly improves retention. Per-visit forgetting relative to the best previous end-of-visit loss, served loss, serving gap and both versions' losses are in [version retention](results/analysis/version_retention.csv); complete pre/post visit matrices remain in each raw `boundaries.json`. The observers cause **no** differences in these quantities because the underlying trajectory is shared.

Unknown-context probes use the frozen model with A's context scalar set to zero and the latest-observed A-version EMA fallback. They retain `version_unknown` and never produce version-certified evidence. They are an evaluator-only identifiability diagnostic, not a learned latent-regime inference system. [Mathematical limit](MATHEMATICS.md).

## Verification, resources and provenance

The package contains 14 passing contract tests; a disjoint 100-step profile; the pre-development source/configuration lock; all 24 raw trajectories and 2,880 packed checkpoints; exact counters; full confusion tables including deferrals/unobserved states; error strata by expert, capability and ages; and two scientific figures in PNG/PDF. Independent code recomputed all 28,800 reference losses, reconstructed evidence provenance, reproduced ten steps from each of 24 disk checkpoints, and re-counted primary declarations directly from raw rows.

The live evidence/manager payload is exactly **14,336 bytes**, with 3,584 parameter bytes and fixed common engine/instrumentation payload separately disclosed. Actual process memory is larger: the largest trajectory process RSS was about 65.0 MB; a traced profile reported a 5.76 MB Python allocation peak including the harness. [Exact field offsets](verification/layout.json), [memory boundary](MEMORY.md), [resource ledger](results/resource_ledger.jsonl), [resource report](RESOURCES.md).

No development trajectory was discarded or rerun. Three non-scientific failures are retained: pytest initially inherited an unavailable coverage-plugin flag; the report builder omitted an absent zero-count category; the first disk verifier failed to restore a scalar as a mutable zero-dimensional array. Reporting and checkpoint-decoding helpers corrected the latter issues without changing the locked learner, observer rules, generator, thresholds or raw development results. [Correction record](VERIFICATION.md).

All 7,153 prior tracked files are preserved: 7,152 in place, and the previous root README exactly in the [versioned archive](archive/README-at-da90578.md). No historical source or experiment was overwritten. Resource consumption, including failures, remains far below the 7,200 CPU-second ceiling; no GPU, cloud server or robot data was used.

## Independent recommendation and stopping point

Keep the implementation as an auditable instrument for separating old competence estimates, current weights, evidence age and version provenance. **Do not describe the tested M4 estimators as sufficiently reliable for autonomous allocation or retention transfer under this budget.** Reassessment helps some dormant-state measurements, but it does not consistently improve overall estimation error; uncertainty/audit filtering has not achieved the required reliability and coverage together.

The evidence supports an information limitation of this fixed small-buffer design, not a universal impossibility of functional expert state. It does not establish a new allocation rule, protection improvement, superior continual-learning algorithm or publication-level novelty. Stage 4B, migration, alternative matching objectives, learned routing, architecture changes and control experiments remain unexecuted. Stage 5A is complete; the package is published for review, and work stops here.
