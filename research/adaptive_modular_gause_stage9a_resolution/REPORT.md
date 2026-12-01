# Stage 9A — completed independent CLEAR validation

**1 December 2026. Complete: 204 development trajectories, seventeen complete computational preflights, 408 reporting trajectories, sixteen primary tests and 3,840 retention guards. No comparison meets the prospective joint success criterion. Stop for manuscript review.**

The feature-reproducibility problem was resolved within the approved historical path. The independent-data experiment does **not** support promoting fine-grained modular candidate C as a practically superior continual-learning method. C has small, statistically detectable prediction gains over routing-matched F and nonempty matching E, but misses the two-percentage-point practical threshold and fails retention guards. C performs worse than the monolith and every external replay baseline under both SGD and A-GEM. These conclusions concern this fixed CLEAR recurrence adaptation, not all modular architectures.

[Approval](USER_APPROVAL.md) · [prospective seventeen-arm contract](../adaptive_modular_gause_stage9a/PROTOCOL_AMENDMENTS.md) · [source lock](verification/reporting_source_lock.json) · [all statistics](analysis/statistics.json) · [raw results](results/reporting) · [reproduction](REPRODUCE.md) · [recommendation](RECOMMENDATION.md).

## Feature resolution and frozen data

One development-only diagnosis identified a historically documented center-crop rounding difference. The historical half-up offset changes exactly the five originally failing crops by one pixel; the 27 passing crops are unchanged. The corrected recipe passed both unchanged tolerances for **32/32 original images and 64/64 additional images**. The additional IDs were locked before diagnosis and their discrepancies inspected only after the recipe freeze. Relative L2 maxima were 8.293e-7 and 7.646e-7; maximum coordinate errors were 1.788e-7 and 2.086e-7, respectively. Limits remained 1e-4 and 5e-4 per image.

All **32,983 eligible released training vectors** remain unchanged. Exactly **5,500 test vectors were generated locally** with the released frozen bucket-0 MoCo encoder, strict loading, evaluation mode, CPU-only inference and no gradients. They are not publisher-provided test features. No test labels or model-performance outcomes selected preprocessing. The full-regeneration fallback was unused. The historical recipe is credible and validated on 96 images; the publisher's exact installed environment and universal reproduction of every training vector are not established.

The earlier 27/32 gate failure remains unchanged in the [prior report](../adaptive_modular_gause_stage9a_continuation/REPORT.md). The [feature-resolution checkpoint](FEATURE_RESOLUTION_REPORT.md), [per-image measurements](results/historical_additional64.json), [independent feature gate](verification/feature_gate.json), [frozen data gate](intake/final_data_gate.json) and [manifests](intake) preserve the complete trail. Passing intake was published at `36e2d87` before fitting; verified implementation, development, preflight and reporting locks were published at `ca96197` before reporting.

## What was tested

This is a **minimally deduplicated CLEAR-10 2022 recurrence adaptation**, with all eleven released classes including BACKGROUND. Bucket 0 is excluded. Seventeen fixed exclusions remove one train/test content duplicate and sixteen within-training duplicates. Frozen partitions contain 1,056 development-fit images, 264 development-evaluation images and 31,663 reporting-training images. No split, encoder or architecture changed after outcomes became available. [Split amendment and limitations](../adaptive_modular_gause_stage9a_continuation/DATA_AMENDMENT.md).

The twenty observed episodes are `1a 2a 3a 4a 1b 5a 2b 6a 3b 7a 4b 8a 5b 9a 6b 10a 7b 8b 9b 10b`. Each reporting trajectory consumes all 31,663 training examples once in 1,993 packets. Twelve within-cell order randomizations and two paired initializations yield 24 trajectories per configuration. The same first 32 packets train every method but are excluded from primary prediction scoring. They lie within reporting episode 1a; the identical prefix extends into 2a in the shorter development stream.

Inputs are 2,048 frozen feature coordinates, normalized per example, plus ten public bucket-context coordinates. There is no learned encoder or router. A is a width-32 monolith; B/E/F are two width-16 experts with balanced matching, nonempty matching and local EMA path selection respectively. C uses four width-8 modules with six additive two-module paths; H uses four width-7 modules. These six architectures each use SGD and A-GEM. External controls are ER, DER++, ER-ACE, the published PVBF-D ablation and linear ER. D and learned-router G were not tested here.

All arms have the same 120-record reservoir allowance, at most sixteen replay accesses per packet, public context information and one committed update. SGD cores do not use replay for their loss; equal access limits do not imply equal realized replay work. All twelve core configurations selected the shared development learning rate .03; ER selected .1, and the other four external controls .03, from the fixed {.01,.03,.1} grid. No reporting outcome selected these settings.

External methods are **bounded frozen-feature adapters**, not replications of their original image-network experiments. ER-ACE follows the paper's current-batch class set rather than the author's label-index suffix operation; PVBF-D omits D-CWR and fails closed on undefined correlation normalization. No such degeneracy occurred. These choices and independent objective/gradient fixtures were documented before fitting. [Implementation](IMPLEMENTATION.md) · [baseline fidelity and differences](BASELINE_ADAPTERS.md) · [source pins](sources/baselines.json).

## Prediction and retention outcomes

The primary prediction outcome averages pre-update classification error equally across class, recurrence half and bucket. Ordinary example-weighted error and cross-entropy are separate outcomes. The two initializations are averaged **within each order first**. Inference uses twelve paired order-level differences on one fixed dataset, not twelve independent datasets. Ordinary intervals below are 95% t intervals with 11 degrees of freedom. All sixteen tests share one Holm correction; conservative simultaneous intervals are in the complete tables.

A qualifying comparison requires a C-minus-reference difference of at most **−2 percentage points**, an ordinary interval wholly below zero, Holm p<.05, at least eight improving orders and **all 240 retention guards**. Each guard permits at most +2 points of retained error at one of twenty endpoints in one order. This is an operational harm limit, not a statistical noninferiority proof.

| Configuration | Prediction error (%) | Mean twenty-endpoint error (%) |
|---|---:|---:|
| A_sgd | 11.398 | 14.332 |
| A_agem | 11.319 | 14.358 |
| B_sgd | 14.101 | 17.613 |
| B_agem | 13.994 | 17.394 |
| C_sgd | 12.605 | 16.212 |
| C_agem | 12.494 | 15.860 |
| E_sgd | 13.270 | 16.730 |
| E_agem | 13.131 | 16.514 |
| F_sgd | 12.648 | 16.194 |
| F_agem | 12.550 | 15.846 |
| H_sgd | 13.054 | 16.233 |
| H_agem | 12.910 | 16.150 |
| ER | 11.619 | 15.456 |
| DER++ | 10.965 | 13.806 |
| ER-ACE | 11.253 | 13.997 |
| PVBF-D | 11.204 | 13.719 |
| linear-ER | 10.907 | 14.839 |

The twenty-endpoint average is descriptive and cannot replace individual guards. Linear ER has the lowest mean prediction error and PVBF-D the lowest mean endpoint error in this table; rankings among external baselines were not additional primary hypothesis tests.

| Comparison | C − reference (points) | Ordinary 95% interval | Holm p | Improving orders | Failed guards / 240 |
|---|---:|---|---:|---:|---:|
| C_sgd / F_sgd | -0.043 | [-0.075, -0.011] | 0.0129 | 10/12 | 4 |
| C_sgd / E_sgd | -0.665 | [-0.778, -0.552] | 2.12e-07 | 12/12 | 13 |
| C_sgd / A_sgd | +1.207 | [+1.163, +1.251] | 5.2e-14 | 0/12 | 103 |
| C_sgd / ER | +0.986 | [+0.909, +1.063] | 7.57e-11 | 0/12 | 49 |
| C_sgd / DER++ | +1.640 | [+1.573, +1.707] | 1.61e-13 | 0/12 | 156 |
| C_sgd / ER-ACE | +1.352 | [+1.281, +1.422] | 1.48e-12 | 0/12 | 126 |
| C_sgd / PVBF-D | +1.401 | [+1.331, +1.470] | 1.01e-12 | 0/12 | 142 |
| C_sgd / linear-ER | +1.697 | [+1.624, +1.771] | 2.79e-13 | 0/12 | 108 |
| C_agem / F_agem | -0.056 | [-0.083, -0.030] | 0.00142 | 11/12 | 5 |
| C_agem / E_agem | -0.638 | [-0.748, -0.527] | 2.12e-07 | 12/12 | 4 |
| C_agem / A_agem | +1.175 | [+1.117, +1.234] | 1.02e-12 | 0/12 | 70 |
| C_agem / ER | +0.875 | [+0.798, +0.951] | 2.26e-10 | 0/12 | 24 |
| C_agem / DER++ | +1.529 | [+1.459, +1.599] | 4.81e-13 | 0/12 | 116 |
| C_agem / ER-ACE | +1.241 | [+1.160, +1.321] | 1.2e-11 | 0/12 | 90 |
| C_agem / PVBF-D | +1.290 | [+1.218, +1.361] | 2.35e-12 | 0/12 | 116 |
| C_agem / linear-ER | +1.586 | [+1.512, +1.661] | 6.18e-13 | 0/12 | 82 |

Negative differences favor C. **All sixteen differences are statistically detectable after Holm correction**, but four favor C by less than the practical threshold and twelve favor the references. No prediction-pass or joint-success flag is true. C/F improves 10/12 orders under SGD and 11/12 under A-GEM, but violates four and five guards respectively. Its worst C/F harms are +2.55 and +3.45 points. C/E improves every order under both rules but violates thirteen and four guards. Against the monolith and each external baseline, C loses prediction in every order under both rules.

![All sixteen paired prediction differences](figures/prediction_effects.png)

[Full-precision tests and simultaneous intervals](analysis/tests.csv) · [all 3,840 guard rows](analysis/guards.csv) · [worst harms and affected orders](analysis/guard_summary.json).

![Worst order-specific retained-error harm at each endpoint](figures/retention_guards.png)

## Allocation and mechanism interpretation

**Every C training update in every reporting trajectory used path 0, comprising modules 0 and 1. Modules 2 and 3 received zero updates.** This holds separately for SGD and A-GEM. Every F update likewise trained expert 0, leaving expert 1 unchanged. Actual changed-block counts, selected training paths and served paths were checked separately. Thus the experiment does not demonstrate acquired multi-path specialization or learned compositional reuse, even though C implements genuine composed predictions and joint gradients. [Allocation counts](analysis/allocation.json).

C occasionally served other paths at a newly observed context before it had feedback, but learned on the same pair thereafter. A **post-hoc descriptive decomposition of existing traces**, without refitting or additional model evaluations, attributes −.04977 points of the SGD C/F difference to first-observation packets and +.00693 to all other packets; A-GEM contributions are −.05128 and −.00496. These weighted contributions sum to the primary differences. This associates most of the tiny net gain with cold-context serving; it does not isolate a causal mechanism.

C's active pair and F's active whole expert have mathematically coupled initial functions, but their floating-point training trajectories and saved final parameters are not identical. No bitwise-equivalence or rounding-only explanation is claimed. [Saved-trace/state comparison and limitations](analysis/saved_CF_comparison.json). Useful removal contribution, prediction activation, training exposure, semantic specialization and independently redundant competence remain distinct. Neither a useful module in an additive path nor a target-informed best-path diagnostic establishes those stronger properties.

## Acquisition, recurrence and secondary groups

All twenty snapshots retain served error, cross-entropy, best complete-path error, removal contributions and class numerators. [Acquisition, pre-return, post-return, final, forgetting and recovery values](analysis/retention_curves.csv) and [complete diagnostics](analysis/diagnostics.csv) report these outcomes without changing the primary criterion. Forgetting is pre-return minus acquisition error; recovery is pre-return minus post-return error. Best-path selection uses evaluator targets and is not a deployable causal router.

All **326,400 secondary snapshot/group records** are included in [secondary_snapshots.csv](analysis/secondary_snapshots.csv). Source-represented and source-absent groups contain 3,602 and 1,898 images, based on the original released training photographer roster. They are descriptive evaluation views, not independent replications or guaranteed subject-disjoint generalization. Source-absent bucket-10 hockey has no examples: its eleven-class macro and the overall mean of those macros remain **undefined**, rather than silently dropping a class.

Final ordinary example-weighted source-represented/source-absent error is 14.36%/18.85% for C/SGD and 13.86%/18.49% for C/A-GEM; these unequal-class metrics do not replace primary macros. The within-bucket/class deduplicated group has 5,498 images and changes C's final macro by about +.006 points under either rule. A cross-bucket duplicate remains in both cells. [All configuration/group values and validity flags](analysis/subgroup_summary.json). No secondary result rescues a failed primary criterion.

## Verification, resources and preservation

Verification covers independent autograd/finite-difference gradients, matching cardinalities and ties, causal prediction and evaluator non-mutation, complete-path replay and overlap, short-batch normalization, zero updates to ineligible blocks, reservoir membership, checkpoints and all seventeen continuations. The complete ten-context preflight used development images only. Fresh reporting then ran once with frozen matrix, seeds, source, rates and analysis.

Independent reconstruction checked **408 trajectories, 813,144 updates, 81,600 evaluator states and 113,520,000 raw per-example path decisions**. A separate calculation verified all sixteen tests, simultaneous intervals, integer retention boundaries and 3,840 guards. [Learner checks](verification/learners.json) · [runner checks](verification/runner.json) · [development selection](verification/development.json) · [preflight reconstruction](verification/preflight_trajectories.json) · [reporting reconstruction](verification/reporting_trajectories.json) · [statistical verification](verification/statistics.json).

The conservative prospective projection was 17,364.02 CPU seconds, including the 3,600-second analysis reserve, below 28,800. Actual reporting charged **4,743.60 CPU seconds**, including its launcher, and took 2,408.42 wall seconds with two single-thread numerical workers. Reporting reconstruction charged another 697.35 CPU seconds. All prior intake, failure and verification charges remain in the cumulative ledger. [Resource account](RESOURCES.md) · [final cumulative summary](results/resource_summary.json) · [append-only ledger](results/resource_ledger.jsonl).

C's complete trajectory CPU averaged 9.70 versus F's 8.67 seconds for SGD, and 15.64 versus 15.05 for A-GEM. Sparse serving did not imply less total learning computation: all modules were evaluated for EMA evidence. Full timings include diagnostics and serialization, so they are not isolated deployment latency. Memory stayed below all manager, scratch and process bounds. The frozen encoder's 23.5 million parameters and inherited pretraining are separate from the small trainable heads; this is not an end-to-end low-cost learning claim.

[Final package audit](verification/final_checks.json) and [artifact hashes](verification/artifact_manifest.json) preserve scientific sources and previous evidence. Raw images, encoder weights, feature arrays and replay-containing checkpoints remain outside Git; published compressed arrays contain model predictions/losses, not input features. The [feature-resolution checkpoint](FEATURE_RESOLUTION_REPORT.md) and [previous README](archive/README-at-5d12300.md) preserve intermediate claims and status wording as provenance.

## Conclusion and stopping boundary

The independent-data result narrows the supported contribution: fixed-resource evaluation, explicit separation of serving/allocation/exposure, and reproducible conditional or negative mechanism evidence. It does not establish practically superior segmentation, learned compositional reuse, a validated new algorithm, novelty, robotics or world-model/control benefit. Source overlap, frozen features, public bucket contexts, one dataset, two initialization draws and bounded baseline adapters constrain generalization.

**Stage 9A is complete. Publish the full evidence and stop for manuscript review.** No further routing variant, architecture development, benchmark, protection sweep or follow-up experiment is initiated. [Recommendation and publication readiness](RECOMMENDATION.md).
