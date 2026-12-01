# Completed bounded routing-opportunity diagnosis

**No new neural training occurred.** One fixed pass read existing Stage 7A states and reused their probes; no router, classifier, regression probe or learner was fitted. This is exploratory evidence conditional on the previously observed benchmark. Stage 7A's failed overall-benefit decision remains unchanged. [Pre-analysis plan](DIAGNOSIS_PLAN.md), [input/source lock](configs/diagnosis_lock.json), [raw diagnostics](analysis), [checks](analysis/diagnosis_checks.json).

## Scope and what the numbers mean

Read acquisition/recurrence curves for all 288 Stage 7A trajectories. Evaluate per-input opportunity only for C and D: 96 trajectories, 33 predetermined state/capability points each, hence **3,168 records** on the original 2,048-example probes. The points cover visit start/end, acquisition/recurrence and all retained endpoint locations. Recomputed path losses agree exactly with archived noisy probe losses. The diagnosis charged **10.421377 CPU seconds**, below its separate 300-second bound; resource-ledger overhead and later summarization/verification are recorded separately.

At fixed parameters, a *best fixed path* selects one complete pair for a capability's entire probe. An *input oracle* chooses a different complete pair for each input using the evaluator target. The two-path oracle first chooses the best set of two complete pair-predictors, then uses target information to choose between them per example. “Two paths” here does not mean two individual modules: each C path already contains two modules.

To avoid interpreting noise-fitting as useful opportunity, the main table uses the generator's **conditional mean** μ(x), evaluated only on the same saved probe inputs. These values omit observation-noise risk; they are not the original noisy benchmark MSE. No learner sees μ, oracle routes or these probes. Means first aggregate the scheduled points within a trajectory, average paired initializations, then average twelve environments. Repeated states are not independent experiments; no new significance tests are performed.

## Input-level complementarity is present

For **C with A-GEM**:

| Measurement phase | EMA served mean-target MSE | Best fixed path | Input oracle using best two paths | Input oracle using all six paths |
|---|---:|---:|---:|---:|
| First acquisition, five capabilities | .342081 | .341308 | .197005 | .108634 |
| Before seven recurrence visits | .411450 | .385214 | .203960 | .094636 |
| Final, five capabilities | .303282 | .301720 | .166185 | .072132 |

![Conditional-mean routing opportunity](figures/routing_opportunity.png)

The fixed selector is already close to the best fixed path at acquisition and final evaluation. The larger opportunity comes from different inputs favoring different complete functions. Before recurrence the most frequent conditional-mean winner accounts for only **33.15%** of inputs on average. The best-two-path oracle also improves substantially, so the effect is not solely the extra minimum over six alternatives. Still, both oracle selectors use target knowledge and neither is deployable.

C under SGD shows the same qualitative pattern: before recurrence, best fixed-path MSE is **.407265**, the best-two-path oracle is **.211777**, and the six-path oracle is **.104020**. For D with A-GEM the corresponding values are **.448383, .289094 and .247650**. D has only three possible paths, so these oracle gaps are not a controlled comparison of sharing alone.

The noisy-target oracle's choices incur **.006755** additional conditional-mean loss over the mean-target oracle for C/A-GEM before recurrence. This distinguishes noise-sensitive selection from the much larger mean-target complementarity gap. It does not remove the optimism of knowing μ. Full noisy/mean-target tables, winner shares/entropy, and fixed input-sign-bin route distributions are retained. No classifier was trained on those bins. A linear top-2 router has restricted decision regions, so realizability remains untested.

## Fixed-route retrieval cannot repair all observed harms

For each served endpoint, the exact descriptive identity is

`C served − reference served = (C best − reference best) + (C retrieval gap − reference retrieval gap)`.

Here all Stage 7A selectors use one fixed path per queried capability, so each gap is nonnegative. The first term is an available fixed-path difference at that state; it is not automatically a causal forgetting effect. We also ask whether replacing **only C's fixed selector** with its evaluator-best fixed path would remove a failed served guard while leaving the reference unchanged.

| Comparison | Failed served guards (out of 120) | Repairable by that fixed-path oracle | Failed original best-path guards (out of 120) |
|---|---:|---:|---:|
| C/F, SGD | 22 | 16 | 6 |
| C/F, A-GEM | 20 | 7 | 13 |
| C/E, SGD | 30 | 20 | 10 |
| C/E, A-GEM | 25 | 7 | 18 |

Thus C/F A-GEM has **13 served failures remaining even after perfect fixed-path retrieval**, as well as thirteen original best-path failures. The two sets need not be identical because their reference values and tolerances differ. This rules out explaining every failure by stale EMA selection alone. It does not rule out input-dependent compositions that differ from every fixed path, nor show that such a composition can be learned causally.

Preserve the earlier endpoint evidence: C has favorable A1 retention but worse early A0 retention. Its A-GEM A0-before-first-return best-path loss is approximately .281617 versus F's .245831. C's original 3.49% A-GEM prediction advantage over F remains a modest supported effect that failed the complete criterion. Neither oracle analysis changes it nor cancels its guards. [Original report](../adaptive_modular_gause_stage7a_execution/REPORT.md).

## Utilization and starvation

In each update rule, **5/96 C module–trajectory records** have zero post-prefix learning opportunities. The longest observed C idle spell is the full 1,100 post-prefix updates. Under A-GEM, 7/96 records receive fewer than 5% of post-prefix opportunities. D has 14/96 zero-opportunity records under each rule; its mandatory shared module's frequent use must not be confused with emergent specialization. These are descriptive correlated module records, not independent sample counts.

All route counts, opportunity fractions and actual updates remain in the Stage 7A artifacts; [starvation_summary.csv](analysis/starvation_summary.csv) summarizes them. A task/version selector can leave capacity idle. A deterministic learned gate can also collapse or starve modules; the diagnosis does not establish that it will fix utilization. Useful contribution, activation, semantic specialization and independent redundancy remain different claims.

## Recommendation from this bounded component

The conditional-mean opportunity is substantial enough to justify **proposing one conventional learned top-2 experiment**. It does not justify training on the evaluator, promising a retention repair, adding a balancing/freeze sweep or reopening the historical GAUSE mechanisms. The proposed protocol directly tests the unresolved learnability/performance/resource question and ends this benchmark's focused routing branch after that single separately approved study.
