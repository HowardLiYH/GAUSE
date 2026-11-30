# Stage 5C: Flexible learning allocation — final report

**Decision: retain balanced matching as the working reference; preserve nonempty matching as a promising experimental comparator, not a validated retention-safe replacement. Close this feasible-set study.**

Relaxing equal task counts produced a substantial, consistent prediction benefit in the versioned calibration context. Nonempty matching reduced paired prediction loss by **14.63% with SGD and 19.49% with A-GEM**, improving **12/12 environments** under each rule. However, its retention guards failed in **10/12 and 8/12 environments**, chiefly for A1 before its recurrence. Unrestricted matching also improved calibration prediction but had more concentration and retention failures. The original balanced benchmark showed no reliable prediction benefit. **None of the twelve primary contrasts passed the joint prediction, consistency and retention criterion.**

This is evidence that equal task counts can be a harmful architectural constraint in a tested context, together with evidence that removing that constraint does not solve retained knowledge. It is neither a null result about every outcome nor a validated superior continual-learning algorithm.

## Design and implementation

The [final tie-case correction](TIE_CORRECTION.md) qualifies the requested switching-threshold statement: a challenger needs more than τ to strictly improve a workload’s penalized cost, but the historical global tie rule can also switch a tied coordinate when another coordinate improves. The original explanation and diagnostic helper are archived; the actual experimental allocator and results did not change.

The [directive](USER_STAGE5C_DIRECTIVE.md), [critical design review](DESIGN_REVIEW.md), [mathematics](MATHEMATICS.md), [protocol](PROTOCOL.md) and [configuration](configs/protocol.json) define the study. Only the feasible map set changed: 6 balanced maps, 14 nonempty maps, or all 16 maps. Costs, EMA, initial acquisition, switching penalties, deterministic tie rules, serving, gradients, protection and each benchmark’s observation/memory contract remained fixed. Two width-16 tanh experts contain 448 parameters. All six arms received exactly one committed update per round.

Original: 12 fresh environments, four per true hidden pairing stratum; two initializations; unchanged and changed A; 900 steps; learning rate .1, switch cost .03, EMA .2; 128 replay examples. Calibration: 12 independent fresh environments without invented strata; two initializations; 1,200 steps; learning rate .03, switch cost .1, EMA .2; five versioned capability records within 14,336 packed evidence/metadata bytes. Latest observed A-version EMA supplies the A-parent ownership cost. A0 is retained after A1. The inherited initial 100-step A acquisition is common to every policy and rule.

All **432 reporting trajectories / 432,000 committed updates** were completed, with no failed or discarded reporting run, no tuning, and no changed decision thresholds. [Seed provenance](configs/seed_audit.json) was selected without performance inspection. [Source locks](configs/source_lock.json) precede the [reporting start](results/reporting_start.json); these are local locks, not external preregistration. Prior artifacts and implementations remain unchanged; the [previous README](archive/README-at-5aa2a58.md) is archived exactly.

The two families are separate contexts. Differences in rates, feedback, memory, schedules and generators prevent attributing the difference between families solely to task structure. This remains synthetic supervised mechanism research, not real-data, label-free, world-model or closed-loop control validation.

## Prediction and the joint decision

Primary loss is causal served minibatch MSE after the common first 100 steps. Initializations are averaged within each environment before relative effects and inference. Negative effects favor the candidate. Intervals below are two-sided, unadjusted 95% t intervals with 11 degrees of freedom; Holm adjustment covers all twelve primary contrasts. Bonferroni simultaneous intervals, absolute paired differences, stratum means and every environment are in [comparisons](analysis/comparisons.json) and [paired environments](analysis/paired_environments.csv.gz). Relative effects average environment ratios and therefore need not equal the ratio of the absolute means.

| Context | Rule | Candidate | Balanced MSE | Candidate MSE | Paired effect [95% CI] | Holm p | Improve /12 | Retention failures /12 |
|---|---|---|---|---|---|---|---|---|
| original unchanged | sgd | nonempty | 0.23135 | 0.23501 | +3.73% [-6.86, +14.33] | 1 | 5 | 5 |
| original unchanged | sgd | unrestricted | 0.23135 | 0.23426 | +3.46% [-6.73, +13.66] | 1 | 5 | 5 |
| original unchanged | agem | nonempty | 0.22721 | 0.23316 | +4.76% [-6.51, +16.04] | 1 | 5 | 4 |
| original unchanged | agem | unrestricted | 0.22721 | 0.23262 | +4.57% [-6.49, +15.64] | 1 | 5 | 4 |
| original changed | sgd | nonempty | 0.35086 | 0.34718 | +0.13% [-6.97, +7.24] | 1 | 4 | 6 |
| original changed | sgd | unrestricted | 0.35086 | 0.34396 | -0.85% [-7.12, +5.43] | 1 | 5 | 6 |
| original changed | agem | nonempty | 0.34435 | 0.34336 | +0.63% [-6.25, +7.52] | 1 | 4 | 6 |
| original changed | agem | unrestricted | 0.34435 | 0.34622 | +1.49% [-6.14, +9.12] | 1 | 4 | 6 |
| calibration versioned | sgd | nonempty | 0.36026 | 0.30726 | -14.63% [-16.20, -13.07] | 4.87e-09 | 12 | 10 |
| calibration versioned | sgd | unrestricted | 0.36026 | 0.31548 | -12.28% [-15.00, -9.57] | 6.89e-06 | 12 | 11 |
| calibration versioned | agem | nonempty | 0.37829 | 0.30412 | -19.49% [-21.71, -17.26] | 8.78e-09 | 12 | 8 |
| calibration versioned | agem | unrestricted | 0.37829 | 0.30976 | -18.02% [-20.57, -15.46] | 7.97e-08 | 12 | 10 |

All four calibration comparisons pass the prediction margin (mean ≤−10%), uncertainty and environment consistency conditions. All fail retention. The eight original comparisons fail to establish a reliable practical prediction benefit; they also have retention failures. This does not prove equivalence or universal harm. No stratum requirement was applied to calibration.

![Primary paired effects](figures/paired_effects.png)

![Absolute prediction outcomes](figures/prediction.png)

Secondary nonempty versus unrestricted comparisons use a separate six-comparison Holm family. These do not replace the primary gates:

| Context | Rule | Nonempty vs unrestricted | 95% CI | Secondary Holm p |
|---|---|---|---|---|
| original unchanged | sgd | +0.22% | [-1.30, +1.75] | 1 |
| original unchanged | agem | +0.19% | [-1.81, +2.19] | 1 |
| original changed | sgd | +0.89% | [-0.31, +2.10] | 0.657 |
| original changed | agem | -0.72% | [-2.09, +0.65] | 0.818 |
| calibration versioned | sgd | -2.58% | [-4.26, -0.89] | 0.0378 |
| calibration versioned | agem | -1.70% | [-4.22, +0.82] | 0.666 |

Calibration SGD favors nonempty over unrestricted by 2.58% (secondary Holm p≈.038), below the 10% practical margin. The A-GEM secondary difference is uncertain. Neither secondary contrast establishes a generally superior replacement.

## What changed in allocation and actual learning

In calibration, nonempty matching spends 97.56% (SGD) / 98.73% (A-GEM) of post-prefix rounds in the ABC/D parent grouping, an unequal assignment excluded by hard balance. A denotes the parent slot, including whichever A version was most recently observed. This measured correspondence supports the useful-grouping interpretation; it does not prove that this map is globally optimal or isolate grouping as a causal mediator.

| Context | Rule | Policy | 2/2 | Unequal nonempty | All to one | Expert 0 updates | Expert 0 serving | Mean longest expert 1 idle streak |
|---|---|---|---|---|---|---|---|---|
| calibration versioned | agem | balanced | 100.0% | 0.0% | 0.0% | 62.3% | 74.0% | 292 |
| calibration versioned | agem | nonempty | 1.3% | 98.7% | 0.0% | 80.9% | 80.9% | 395 |
| calibration versioned | agem | unrestricted | 0.1% | 76.0% | 23.9% | 87.1% | 86.9% | 587 |
| calibration versioned | sgd | balanced | 100.0% | 0.0% | 0.0% | 62.4% | 73.5% | 292 |
| calibration versioned | sgd | nonempty | 2.4% | 97.6% | 0.0% | 80.1% | 80.1% | 390 |
| calibration versioned | sgd | unrestricted | 2.7% | 71.1% | 26.1% | 85.9% | 85.8% | 587 |
| original changed | agem | balanced | 100.0% | 0.0% | 0.0% | 50.0% | 51.1% | 171 |
| original changed | agem | nonempty | 68.6% | 31.4% | 0.0% | 54.4% | 55.0% | 184 |
| original changed | agem | unrestricted | 65.6% | 26.6% | 7.8% | 57.8% | 57.9% | 221 |
| original changed | sgd | balanced | 100.0% | 0.0% | 0.0% | 50.0% | 51.1% | 171 |
| original changed | sgd | nonempty | 68.7% | 31.3% | 0.0% | 54.3% | 55.1% | 183 |
| original changed | sgd | unrestricted | 65.6% | 32.1% | 2.4% | 55.6% | 55.7% | 193 |
| original unchanged | agem | balanced | 100.0% | 0.0% | 0.0% | 50.0% | 50.9% | 171 |
| original unchanged | agem | nonempty | 69.2% | 30.8% | 0.0% | 56.3% | 57.0% | 196 |
| original unchanged | agem | unrestricted | 67.7% | 19.8% | 12.5% | 61.0% | 61.1% | 283 |
| original unchanged | sgd | balanced | 100.0% | 0.0% | 0.0% | 50.0% | 50.9% | 171 |
| original unchanged | sgd | nonempty | 72.2% | 27.8% | 0.0% | 55.4% | 56.2% | 188 |
| original unchanged | sgd | unrestricted | 69.7% | 20.3% | 9.9% | 59.5% | 59.6% | 263 |

All frequencies are post-prefix; the idle-streak column counts actual rounds without a committed update. Exact labeled 3/1 versus 1/3 and 4/0 versus 0/4 fractions, episode durations, switches and protection composition are retained in [environment metrics](analysis/environment_metrics.csv) and [ownership episodes](analysis/ownership_episodes.csv.gz). The initial expert-0 acquisition anchors persistent identity; asymmetry is not evidence of intrinsic expert quality. Serving is selected before current targets, while owner maps are recorded after the current allocation decision.

Unrestricted calibration spends 26.13% / 23.91% of rounds in 4/0 ownership. Expert 1 receives only 14.09% / 12.89% of post-prefix updates, compared with 19.87% / 19.07% under nonempty matching. Nevertheless unrestricted calibration still beats balanced matching on average prediction. Concentration is therefore not automatically failure. It is associated here with reduced backup training and extra retention problems, not proved to cause every loss.

Nonempty ownership does not ensure balanced updates: only the active workload triggers a commit. Likewise, an idle expert remains present, scored and available to serve or regain ownership. Task counts, update counts and serving counts are different measurements; none estimates required neural parameter capacity.

![Ownership counts](figures/ownership.png)

![Training and serving utilization](figures/utilization.png)

## Version-specific retention, acquisition and recovery

Each original environment has six protected endpoints; each calibration environment has twenty, including separate A0/A1 recurrence and final-state checks. The candidate must stay within max(.01, 10% of the balanced endpoint) at **every** endpoint in **every** environment. [All 2,304 primary and secondary endpoint checks](analysis/retention_guards.csv.gz) remain available; no old version was declared obsolete.

| Rule | Policy | Failed versioned endpoints (environment counts) |
|---|---|---|
| sgd | nonempty | A1_before_return: 10/12; A1_before_return_best: 10/12; final_BCD_best: 2/12; final_BCD: 1/12 |
| sgd | unrestricted | A1_before_return: 10/12; A1_before_return_best: 10/12; BCD_after_A1_best: 6/12; final_BCD_best: 6/12; final_BCD: 4/12; A0_before_return2: 2/12; A0_before_return2_best: 2/12; A0_after_A1: 1/12; A0_before_return1: 1/12 |
| agem | nonempty | A1_before_return: 8/12; A1_before_return_best: 8/12; final_A1: 1/12; final_A1_best: 1/12; A0_before_return1: 1/12; A0_before_return1_best: 1/12 |
| agem | unrestricted | A1_before_return: 8/12; A1_before_return_best: 8/12; final_BCD: 6/12; final_BCD_best: 6/12; A0_before_return2: 5/12; A0_before_return2_best: 5/12; BCD_after_A1_best: 4/12; A0_before_return1: 2/12; A0_before_return1_best: 2/12; A0_after_A1: 2/12; A0_after_A1_best: 2/12; final_A1_best: 1/12; BCD_before_returns_best: 1/12 |

The main nonempty failure is **A1 before its recurrence**: served and population-best guards both fail in 10/12 SGD and 8/12 A-GEM environments. Because the population-best loss also worsens, changing only prediction serving would not repair this endpoint. The pattern warrants attention to retention inside the experts; it does not by itself prove insufficient capacity or identify the correct protection mechanism.

| Rule | Policy | A0 return 1 served | A0 return 1 best | A0 return 2 served | A0 return 2 best | A1 return served | A1 return best | Final A0 best | Final A1 best | Final BCD best |
|---|---|---|---|---|---|---|---|---|---|---|
| sgd | balanced | 0.3362 | 0.3362 | 0.4800 | 0.4683 | 0.6408 | 0.6298 | 0.2145 | 0.6786 | 0.3586 |
| sgd | nonempty | 0.3005 | 0.3005 | 0.4242 | 0.4242 | 0.7404 | 0.7403 | 0.2041 | 0.6455 | 0.3264 |
| sgd | unrestricted | 0.3353 | 0.3085 | 0.4850 | 0.4850 | 0.7612 | 0.7612 | 0.2070 | 0.6682 | 0.4392 |
| agem | balanced | 0.2789 | 0.2789 | 0.3673 | 0.3456 | 0.6586 | 0.6428 | 0.1913 | 0.6420 | 0.3818 |
| agem | nonempty | 0.2535 | 0.2535 | 0.3495 | 0.3495 | 0.7256 | 0.7256 | 0.1799 | 0.6690 | 0.3085 |
| agem | unrestricted | 0.2646 | 0.2646 | 0.3927 | 0.3927 | 0.7317 | 0.7317 | 0.1855 | 0.6654 | 0.4162 |

Final mean A1 loss alone would miss the earlier A1 recurrence failure. Means can also hide individual environment violations. The fixed checks therefore preserve intermediate old/new version performance separately.

Acquisition coverage uses population-best loss ≤50% of a frozen zero-predictor reference. It is a descriptive threshold, not certified M4 adequacy. First-visit acquisition and ever-acquired coverage are separate. The following calibration counts average over 24 trajectories:

| Rule | Policy | Acquired at first visit /5 | Those retained finally | Ever acquired /5 | Those retained finally |
|---|---|---|---|---|---|
| sgd | balanced | 4.250 | 3.208 | 4.750 | 3.625 |
| sgd | nonempty | 4.333 | 3.458 | 4.750 | 3.833 |
| sgd | unrestricted | 4.333 | 3.250 | 4.667 | 3.583 |
| agem | balanced | 3.792 | 2.917 | 4.583 | 3.542 |
| agem | nonempty | 4.333 | 3.375 | 4.750 | 3.792 |
| agem | unrestricted | 4.250 | 3.333 | 4.625 | 3.625 |

| Rule | Policy | Version | First acquisition best | Mean return served | Mean return best | Mean return end best | Return forgetting vs best earlier endpoint |
|---|---|---|---|---|---|---|---|
| sgd | balanced | A0 | 0.4054 | 0.4081 | 0.4022 | 0.1344 | 0.1611 |
| sgd | balanced | A1 | 0.3522 | 0.6408 | 0.6298 | 0.2645 | 0.2776 |
| sgd | nonempty | A0 | 0.4054 | 0.3624 | 0.3624 | 0.1125 | 0.1537 |
| sgd | nonempty | A1 | 0.3273 | 0.7404 | 0.7403 | 0.2686 | 0.4131 |
| sgd | unrestricted | A0 | 0.4054 | 0.4102 | 0.3968 | 0.1197 | 0.1819 |
| sgd | unrestricted | A1 | 0.3189 | 0.7612 | 0.7612 | 0.2458 | 0.4423 |
| agem | balanced | A0 | 0.4054 | 0.3231 | 0.3122 | 0.1249 | 0.1035 |
| agem | balanced | A1 | 0.3653 | 0.6586 | 0.6428 | 0.2906 | 0.2775 |
| agem | nonempty | A0 | 0.4054 | 0.3015 | 0.3015 | 0.1051 | 0.1186 |
| agem | nonempty | A1 | 0.3306 | 0.7256 | 0.7256 | 0.2847 | 0.3950 |
| agem | unrestricted | A0 | 0.4054 | 0.3287 | 0.3287 | 0.1093 | 0.1407 |
| agem | unrestricted | A1 | 0.3110 | 0.7317 | 0.7317 | 0.2555 | 0.4207 |

The A0 recurrence summary averages two returns for description only; the actual guards test them separately. Detailed recovery after 0/1/5/20/50/100 updates, individual B/C/D recurrences and all dormant task losses are in [probe curves](analysis/probe_curves.csv.gz), [version recovery](analysis/version_recovery.csv.gz) and [capability coverage](analysis/capability_coverage.csv.gz). B/C/D macro guards do not imply that every individual workload is unharmed.

![A0 and A1 retention](figures/version_retention.png)

## Undertrained experts, projection and concentration cases

An expert is labeled previously undertrained only when it had fewer than 50 commits before the visit. This is a diagnostic, not an exploration rule. [All 8,640 expert/visit acquisition records](analysis/expert_acquisition.csv.gz) show prior commits, new commits, start/end active-task loss and progress. Every no-update expert retained exactly the same fixed-probe loss over that visit. The following calibration summaries pool these descriptive records; they are not independent statistical samples:

| Rule | Policy | Undertrained expert-visits | Received no updates | Mean updates | Mean active-task progress |
|---|---|---|---|---|---|
| sgd | balanced | 95 | 37 | 50.8 | 0.4250 |
| sgd | nonempty | 120 | 62 | 40.3 | 0.3870 |
| sgd | unrestricted | 182 | 128 | 22.7 | 0.2057 |
| agem | balanced | 95 | 37 | 50.8 | 0.4250 |
| agem | nonempty | 120 | 63 | 40.1 | 0.3863 |
| agem | unrestricted | 176 | 124 | 23.3 | 0.2134 |

| A-GEM context | Policy | Projection fraction | Raw gradient energy retained | Expert 0 protected members | Expert 1 protected members |
|---|---|---|---|---|---|
| calibration versioned | balanced | 71.78% | 0.8631 | 2.51 | 1.58 |
| calibration versioned | nonempty | 57.17% | 0.9208 | 3.34 | 0.75 |
| calibration versioned | unrestricted | 60.38% | 0.9143 | 3.58 | 0.52 |
| original changed | balanced | 47.67% | 0.9449 | 1.77 | 1.48 |
| original changed | nonempty | 46.58% | 0.9449 | 1.93 | 1.32 |
| original changed | unrestricted | 47.48% | 0.9444 | 2.02 | 1.23 |
| original unchanged | balanced | 42.03% | 0.9708 | 1.77 | 1.48 |
| original unchanged | nonempty | 40.79% | 0.9714 | 1.97 | 1.28 |
| original unchanged | unrestricted | 42.50% | 0.9697 | 2.08 | 1.17 |

A-GEM protects sampled history in the recorded recipient. An aggregate first-order constraint is not a guarantee for every capability or a finite learning trajectory. In calibration, nonempty matching projects less often and retains more gradient energy while still failing A1 retention. This observation does not establish whether sampling, conflicting constraints, finite updates or representation sharing is the causal bottleneck.

| Context | Rule | Environment | Unrestricted prediction effect | All-to-one rounds | Expert 1 updates | Final retained coverage balanced → unrestricted |
|---|---|---|---|---|---|---|
| original unchanged | sgd | 61012 | +34.95% | 6.8% | 42.8% | 4.0 → 4.0 |
| original unchanged | agem | 61012 | +41.61% | 37.5% | 24.9% | 4.0 → 3.0 |
| original changed | sgd | 61012 | +14.57% | 6.4% | 37.3% | 3.0 → 3.0 |
| original changed | agem | 61006 | +21.84% | 19.4% | 18.1% | 3.5 → 2.0 |
| calibration versioned | sgd | 71010 | -5.01% | 4.5% | 35.5% | 3.0 → 3.0 |
| calibration versioned | agem | 71008 | -10.23% | 81.8% | 0.0% | 3.5 → 3.5 |

These cases were selected descriptively as the largest unrestricted relative prediction harm (or smallest gain if all improve) within each context/rule. They are not an additional hypothesis test or proof that concentration caused the outcome. Calibration still improves prediction in these cases; the adverse results include protected-endpoint failures, while the coverage columns show the separate thresholded outcome. No counterfactual exploration or capacity intervention was run.

## Verification, resources and interpretation boundary

**14 tests passed.** Six complete balanced trajectories matched preserved implementations exactly. All 18 preflight checkpoints and twelve reporting checkpoints continued exactly. [Final verification](verification/final_checks.json) independently reconstructs the 18 paired contrasts and all guard arithmetic, checks 17,280 packed version states and preserves all 7,437 prior files. [Additional verification](verification/extra_checks.json) compares full acquisition states in 72 groups and recomputes 1,440 environment-level versioned endpoints directly from raw boundaries. The additional audit was written after the prospective source lock; it changes no estimator, outcome or decision criterion.

The study used CPU only, one worker and one numerical thread. [Resource accounting](RESOURCES.md) includes preflight, references, tests, reporting, analysis, verification and routine-work allowance. [Reproduction instructions](REPRODUCE.md) describe exact sources, seeds, checkpoints and outputs. Equal commits and permitted observations do not imply equal floating-point work: 14/16-map enumeration costs more than six maps, and A-GEM history reads depend on the trajectory. Saved evaluation artifacts are not hidden learner memory.

The positive evidence supports investigating the relationship between allocation and retained knowledge. It does not validate flexible matching as a novel algorithm, establish capacity-aware allocation, show that equal specialization is universally necessary, or justify a GAUSE v5 release. Original GAUSE closure and Stage 5A/5A.1 estimator conclusions remain intact.

## Final recommendation and stop

Keep balanced matching as the working reference because no relaxed policy passes the agreed joint criterion. Preserve the strong calibration prediction benefit of nonempty matching and its measured ABC/D grouping; do not discard this positive result merely because the retention gate failed. Keep nonempty matching as a future experimental comparator, with its limitations visible.

Of the two proposed future priorities, **selective knowledge protection deserves the next design review before fixed-capacity compositional architecture**. The strongest new signal is useful unequal allocation accompanied by a specific population-best version-retention failure. This points more directly to a protection question than to another M2/M4 sweep. It does not establish that a new protection rule will succeed. A credible future design would need to specify which capability is being preserved, how evidence identifies interference, what update/parameter directions are constrained, and how it maintains the same memory/update budget without silently retiring A0 or A1.

Fixed-capacity compositional experts remain a substantive alternative because whole-expert parent ownership cannot express all shared and version-specific components. These results do not demonstrate that compositional structure is required, nor measure the capacity of a shared representation. Capacity-aware work would need operational estimates of available parameter directions, protected directions, sharing, interference, workload demand and future learning requirements; simple task counts supply none of these.

**Stage 5C is concluded.** No additional experiment, soft-balancing sweep, estimator change, new protection mechanism, transfer, compositional implementation, expansion, plasticity renewal or world-model/control work is started. See the [standalone recommendation](RECOMMENDATION.md) and [completion checklist](README.md).
