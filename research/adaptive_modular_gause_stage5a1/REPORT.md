# Stage 5A.1 — Comparative competence and hybrid state estimation

**Completed 30 November 2026.** The saved evidence contains useful comparative information about dormant capabilities, even though it failed Stage 5A's absolute adequacy tests. However, **no candidate passes the prospectively fixed joint selection/assignment gate under both SGD and A-GEM**. Retain EMA as working M2 state and close this particular small-buffer estimator investigation. Do not deploy a hybrid or reopen passive transfer from these results.

The independent next priority is a separately reviewed **flexible/capacity-aware M2 question**, not another competence-certificate sweep. [Recommendation and alternatives](RECOMMENDATION.md). Stage 4B remains deferred. This follow-up performed **zero training updates, zero new sample identities and zero audit-evidence reads**.

## What was tested

We analyzed all **2,880 saved checkpoints** from the existing 24 Stage 5A trajectories: six environments × two initializations × SGD/A-GEM. There are 14,400 capability states, of which 12,000 have observed versions and full eight-example discovery evidence. The primary balanced-matching subset contains **1,944 states** (81 per trajectory), with all four pointer-selected capabilities observed and the checkpoint inside a visit. Environments, not checkpoints, are the independent units; initialization summaries are averaged equally within each environment.

Definitions, thresholds for this exploratory decision and sources were [locked before analysis](configs/analysis_lock.json). The candidates were motivated by already observed Stage 5A outcomes, so this is **exploratory**, not held-out validation. Original Stage 5A adequacy thresholds, memory split, audit rules, failed readiness decision, source and results remain intact.

| Candidate | Active capability | Dormant capability |
|---|---|---|
| A: EMA | Historical EMA | Historical EMA |
| B: discovery | Current eight-example reassessment | Current eight-example reassessment |
| C: phase hybrid | EMA | Discovery reassessment |
| D: fixed blend | EMA | 50% EMA + 50% discovery reassessment |

Unavailable discovery evidence falls back to EMA. Each B/C/D candidate used this fallback in 2,400/14,400 requested capability states (16.7%); all were unobserved versions. There were **zero fallback cases among the 12,000 observed states** at these ten-update checkpoints. Initial EMA values are not evidence of competence. C/D deliberately used EMA in 2,880 active-capability states; this is not counted as an unavailable-data fallback. Candidate letters C/D differ from Stage 5A's freshness/audit observer names.

The analysis reconstructs current discovery loss from saved weights and stored discovery examples. The exact original evaluator probe identities are regenerated solely to measure paired reference uncertainty and checked against all **28,800 archived reference losses**. No new historical samples or consumed audits are used.

## Main comparative findings

An absolute loss estimate and an expert comparison are different objects. If both estimated losses have the same error, their difference can still be correct. Conversely, small absolute errors can reverse a near-tied pair. The [mathematical specification](MATHEMATICS.md) separates absolute estimation, relative ranking, server selection, balanced ownership, retention adequacy and safe transfer.

Below, lower is better. Each number is the equal-environment mean after averaging initializations. Capability metrics use all observed capabilities; assignment metrics use the prospectively specified primary matching subset.

| Foundation | Candidate | Absolute loss MAE | Loss-difference MAE | Wrong expert | Capability-selection regret | Balanced assignment-cost regret |
|---|---|---:|---:|---:|---:|---:|
| SGD | EMA | .29034 | .45841 | 13.60% | .11135 | .01164 |
| SGD | Discovery | .28830 | .40271 | 7.40% | .02344 | .03256 |
| SGD | Phase | .24256 | .33414 | 5.85% | .01636 | .02597 |
| SGD | Blend | .20517 | .29990 | 2.27% | .00800 | .01201 |
| A-GEM | EMA | .22015 | .33811 | 14.32% | .07009 | .00891 |
| A-GEM | Discovery | .25931 | .34953 | 7.70% | .01817 | .03661 |
| A-GEM | Phase | .21649 | .28815 | 5.92% | .01137 | .02767 |
| A-GEM | Blend | .16571 | .22722 | 5.00% | .01000 | .00563 |

The blend reduced capability-selection regret by **92.8% with SGD and 85.7% with A-GEM**, with strict improvements in all six environments under each rule. It also reduced loss-difference MAE in all six environments under each rule. This is substantial **offline comparative information**, not merely better absolute MAE.

But balanced assignment requires more than picking the better expert for each capability. Two-parent ownership constraints and the switching penalty make the sizes of relative advantages matter. Discovery alone and the phase hybrid increased assignment regret in all six environments under both rules. The blend improved mean assignment regret by **36.9% with A-GEM**, but worsened it by **3.2% with SGD**.

![Saved-state selection and assignment diagnostics](results/tables/comparative_decisions.png)

[All environment results](results/tables/competence_by_environment.csv) · [Matching results](results/tables/matching_by_environment.csv) · [Paired changes](results/tables/paired_environment_differences.csv) · [Raw comparisons](results/raw/competence.jsonl.gz).

## Prediction-selection gains require careful interpretation

These capability-selection metrics ask which expert would be preferred for each known capability at a frozen saved state. **They are not a replay of the recorded stream's pre-target predictions.** C/D use EMA unchanged on the current active capability, so their active-capability selections are identical to EMA in this analysis.

| Foundation | Active selection regret: EMA → blend | Dormant selection regret: EMA → blend | Dormant absolute MAE: EMA → blend |
|---|---:|---:|---:|
| SGD | .00127 → .00127 | .14611 → .01012 | .34866 → .23660 |
| A-GEM | .00118 → .00118 | .09185 → .01278 | .25878 → .18715 |

The gains are concentrated especially in workload C: its mean selection regret falls from .50726 to .03153 under SGD and .30868 to .03328 under A-GEM. Several other capabilities already have almost zero selection regret. This concentration limits generalization beyond the fixed schedule and environment family.

A future router would need an explicit timing rule for a returning query: if observing that query immediately makes its capability “active,” C/D would use EMA there too. This study does not invent or test a different phase convention. Therefore the large dormant-query diagnostic improvement must not be promoted to an actual served-loss improvement or validated routing policy.

A post-result descriptive scope check restricted ranking to the **same four pointer-selected capabilities and primary matching checkpoints**. The blend still reduced selection regret (.15309→.01054 SGD; .09279→.01009 A-GEM). Thus the ranking-versus-assignment contrast is not solely caused by comparing five retained versions against four current parent pointers. This is explicitly secondary and changes no gate. [Same-pointer table](results/tables/same_pointer_selection.csv).

## How matching was reconstructed

At a checkpoint, EMA contains the completed round's pre-update scoring loss; discovery uses the saved post-update weights. We compare candidates only as **prospective next decisions before further labels**, freezing the currently observed context and latest-version pointers. Primary analysis excludes visit endpoints. No future task is supplied and no candidate changes a parameter.

Separately, the earlier actual allocation is reconstructed from its EMA and **incoming** incumbent map, without post-update discovery. All 2,880 historical checks passed: 240 forced-prefix checkpoints and 2,640 adaptive-matching checkpoints. The prospective comparison uses the saved **outgoing** incumbent. Agreement with the recorded map is descriptive, not evidence of improved historical allocation.

All six balanced map costs retain switching penalty .1. The reference-optimal map uses the same penalty and saved weights. It is an evaluator-only optimum of the current assignment objective, not an optimal long-horizon learning policy.

The blend agreed with prospective EMA's map in **93.62%** of primary states under both update rules. Its six-environment assignment-regret changes (candidate minus EMA) were:

| Environment | SGD change | A-GEM change |
|---|---:|---:|
| 51001 | .000000 | .000000 |
| 51003 | −.001295 | −.001567 |
| 51004 | +.003255 | −.000297 |
| 51005 | .000000 | .000000 |
| 51006 | +.000100 | −.009172 |
| 51007 | +.000146 | −.008671 |

A secondary algebraic decomposition explains the mean objective changes. With SGD, the blend reduces reference data loss by .002822 but incurs .003189 in switching penalty, giving net cost **+.000368**. With A-GEM it reduces data loss by .006474 with the same mean penalty, giving **−.003285**. These are costs of hypothetical maps, not measured harms from actual switching. They neither prove switching caused historical learning differences nor justify changing the penalty. [Cost decomposition](results/tables/map_cost_decomposition.csv).

![All six environments' assignment changes](results/tables/environment_assignment.png)

The incumbent was produced by EMA, so post-state comparisons naturally start from EMA's own assignment history. A different estimator could produce different future states and incumbents. No same-state result identifies that policy effect.

## Gap size and uncertainty

Ranking errors are not concentrated only at tiny gaps. EMA can retain an obsolete preference after other-task updates. Reassessment and blending remove many large-gap errors, while small-gap ordering remains difficult.

Pooled descriptive counts below retain denominators; environment-level gap strata are also supplied. These counts are not independent replications.

| Foundation | Reference gap | States | EMA wrong | Blend wrong |
|---|---|---:|---:|---:|
| SGD | <.05 | 132 | 29.5% | 28.0% |
| SGD | .05–.15 | 277 | 10.1% | 9.0% |
| SGD | .15–.40 | 920 | 3.4% | 1.7% |
| SGD | ≥.40 | 4,671 | 15.4% | 1.2% |
| A-GEM | <.05 | 188 | 37.2% | 34.0% |
| A-GEM | .05–.15 | 416 | 29.6% | 26.2% |
| A-GEM | .15–.40 | 1,051 | 14.3% | 5.8% |
| A-GEM | ≥.40 | 4,345 | 11.9% | 1.5% |

Paired per-example differences use the same eight examples for both experts. Their variance equals v0+v1−2covariance. Pairing reduced variance relative to the independence approximation in **4,084/6,000 SGD states (68.1%)** and **4,297/6,000 A-GEM states (71.6%)**. It increased variance in the remaining **31.9% and 28.4%**. Pairing is not guaranteed to reduce uncertainty.

The discovery difference interval mean±2 paired SE crossed zero in 3,680/6,000 SGD states and 3,841/6,000 A-GEM states. It included the finite-probe reference difference in 5,448/6,000 (90.8%) and 5,434/6,000 (90.6%), respectively. Neither statistic is a valid population confidence guarantee. The reference difference itself lay within two paired reference SEs of zero in 85/6,000 SGD states and 165/6,000 A-GEM states. No EMA or hybrid confidence interval was invented from unavailable temporal covariance.

Wrong-selection gap means, signed gap errors, gap-magnitude errors, reference-near-tie strata and complete paired variance statistics are retained in [run comparisons](results/tables/competence_by_run.csv), [strata](results/tables/strata_by_environment.csv) and [paired variance](results/tables/paired_variance.csv).

## Freshness, versions and recurrence

All requested splits are reported: active/dormant, oldest discovery observation age, elapsed EMA stream age, parameter updates since each expert's EMA observation, capability version, expert identity, update rule, environment and first acquisition/recurrence. Joint elapsed/model-age cells are included. “First/recurrence” for a dormant capability describes its most recently observed visit, using only trace history.

Model-update age was **not a consistently more informative simple diagnostic** than elapsed age in the prespecified pair-level analysis. For dormant EMA gap error, the average within-initialization Spearman association with maximum expert update age was lower than the elapsed-age association in all six SGD environments and five of six A-GEM environments. These modest, heterogeneous correlations do not identify causation or prove a universal freshness function. Expert-specific absolute-error/update-age tables are supplied separately; no age predictor was fitted. Actual wall-clock observation ages were not recorded, so the comparison concerns stream steps, not seconds.

Old observations are not necessarily wrong-version observations. Each known version in this benchmark has a stationary target function. A0 remains A0 when A1 is active. The ledger excludes incorrectly labeled/version-invalid evidence; this study cannot estimate performance under that separate failure. [Age correlations](results/tables/age_correlations_by_environment.csv) · [Expert strata](results/tables/expert_strata.csv).

## Settings correction and comparability

The independent audit confirms the user's concern. **Stages 2–3 used learning rate .1 and switch cost .03. Stage 5A used .03 and .1.** The Stage 5A constants match the original neural dataclass defaults, whereas Stages 2–3 imported an overridden configuration from the quality-gate study. Stage 5A also changed EMA feedback from 16 current-training examples to eight separate scoring examples.

Stage 5A's description of these values as inherited/remaining fixed was inaccurate. That document is preserved; [PROVENANCE.md](PROVENANCE.md) provides the explicit correction and exact import chain, with a [machine-readable source audit](verification/settings_audit.json). The within-Stage-5A observer comparisons remain paired and valid, but cross-stage comparisons confound settings, environment, memory and information. No retraining or silent hyperparameter correction occurred.

## Practical gates, costs and decision

The prospectively locked joint gate requires ≥10% mean reductions in both selection and assignment regret, strict improvements in ≥4/6 environments, limited gap-error and per-environment harm, and ≤10% extra assessment forward work, under **both** update rules.

| Candidate | SGD gate | A-GEM gate | Both rules |
|---|---|---|---|
| Discovery | Fail: assignment cost | Fail: assignment cost | Fail |
| Phase hybrid | Fail: assignment cost | Fail: assignment cost | Fail |
| Fixed blend | Fail: assignment cost and one environment's harm guard | Pass | **Fail** |

The blend passed the estimation-only dormant MAE gate under both rules, improving it by 32.1% and 27.7%, with improvements in all environments. That is useful information but not a substitute for the failed joint decision gate. No threshold or weight was tuned after results.

The candidates need **zero additional persistent bytes** beyond the existing 14,336-byte evidence/state layout. Stored EMA/discovery means and current context suffice. On-demand blend arithmetic and paired-loss vectors are temporary; no four-candidate cache or additional observations are proposed for a deployed learner. Dormant-only reassessment costs 6,080 model-example forwards per 1,200-step trajectory, compared with 8,000 for reassessing all observed capabilities. Its maximum additional forward fraction is **7.04% for SGD and 6.27% for A-GEM**, excluding evaluator/audit/offline work from the deployable denominator. This accounting assumes reassessment every ten updates as studied; it is not a promise of equal wall-clock overhead in another implementation. The denominator is the instrumented Stage 5A learner, including the nonserved expert's diagnostic prediction and the selected expert's post-update scoring diagnostic. Removing those common diagnostic forwards would raise the SGD hybrid ratio to 6,080/57,600 = 10.56%. That secondary resource observation does not change the locked gate, which already fails overall.

Seven offline tests passed. Independent verification recomputed **57,600 candidate rows**, **11,520 six-map candidate comparisons**, all 96 run-level competence summaries and the elementary assignment-regret bound. All prior files, including every Stage 5A artifact, are unchanged except the root README, whose exact old version is archived. [Checks](verification/checks.json) · [Resource accounting](RESOURCES.md) · [Reproduction](REPRODUCE.md).

**Recommendation:** retain EMA for the working allocator; preserve the positive dormant-comparison finding as exploratory evidence; close this small-buffer estimator branch without another sweep. Prioritize a separately reviewed question about the hard balanced M2 allocation prior. No new estimator, router, protection rule, transfer, architecture or control experiment was started. The completed package is published and work stops for review.
