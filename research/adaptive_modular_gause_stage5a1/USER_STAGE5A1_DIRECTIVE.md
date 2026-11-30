# Adaptive Modular GAUSE — Stage 5A.1: Comparative Competence and Hybrid State Estimation

I have reviewed the completed Stage 5A investigation at commit `27d5380b067f036f4e759c730bca10be646ce294`.

I agree that the prospective readiness gate failed and that the tested functional-state estimators should not currently control allocation, prediction routing or retention transfer.

However, the active-versus-dormant estimation results suggest one focused unresolved research question.

I authorize a bounded offline follow-up using existing saved trajectories and checkpoints only.

## 1. Preserve all Stage 5A findings

Preserve the original protocol, results and failed readiness decision.

Do not retrospectively modify the adequacy thresholds, statistical criteria, audit rules, environment configuration or memory budget.

In particular, preserve the findings that:

- EMA outperforms eight-example reassessment on active capabilities.
- Reassessment has lower average dormant-state estimation error, particularly under SGD.
- Reassessment does not consistently improve overall MAE.
- Freshness-aware and audit-assisted declarations fail the required reliability–coverage combination.
- The version-aware ledger is verified instrumentation, not a validated decision mechanism.
- Retention responsibility transfer remains unauthorized.

## 2. Separate the information requirements of different mechanisms

The previous investigation primarily assessed absolute competence and adequacy certification.

However, M2 matching and prediction routing also depend on relative competence.

Investigate whether an estimator that fails absolute adequacy certification can nevertheless provide useful comparative information.

Distinguish:

1. Absolute loss estimation.
2. Relative expert ranking.
3. Prediction-server selection.
4. Full ownership-map optimization.
5. Absolute retention adequacy.
6. Safe responsibility-transfer verification.

Do not treat these as interchangeable objectives.

## 3. Comparative competence diagnostics

On identical saved model states, compare EMA and discovery reassessment against independent evaluator-only reference losses.

Calculate the estimated difference between the two experts' losses for each capability.

Report:

- Mean absolute error of the estimated loss difference.
- Agreement with the independently better expert.
- Errors in predicted competence gaps.
- Frequency of incorrect rankings.
- Reference-loss gap when the wrong expert is selected.
- Selection regret relative to the independently best expert.
- Accuracy stratified by the actual competence gap.
- Uncertainty for near-tied experts.

Where possible, reconstruct paired per-example squared-loss differences from the existing discovery samples and saved model weights.

Compare paired difference variance with the variance implied by treating the two expert loss estimates independently.

Do not claim that paired comparison always reduces uncertainty.

Treat evaluator-best selection as an offline diagnostic, never a deployable prediction rule.

## 4. Investigate simple hybrid estimators

The active-versus-dormant results motivate considering complementary use of EMA and reassessment.

Compare a small, predefined collection:

A. Existing version-indexed EMA.

B. Current discovery reassessment.

C. Phase-based hybrid: EMA for active capabilities and discovery reassessment for dormant capabilities.

D. Conservative fixed-weight hybrid: EMA for active capabilities and a 50/50 combination of EMA and discovery reassessment for dormant capabilities.

The hybrid candidates are motivated by results already observed, so this entire investigation is exploratory.

Lock their definitions before the new offline analysis.

Do not optimize the weights on the saved outcomes or report the selected best estimator as independently validated.

Where discovery evidence is unavailable, retain a documented EMA fallback. Report fallback frequency.

Do not reuse consumed audit evidence as fresh verification or introduce new historical samples.

## 5. Investigate freshness and model revisions

Analyze estimation accuracy according to:

- Active versus dormant capability.
- Observation age.
- Number of expert parameter updates since the last EMA observation.
- Capability version.
- Expert identity.
- Update rule.
- Environment.
- First acquisition versus recurrence.

Distinguish old but representative evidence from evidence invalidated by a changed target relationship.

Investigate whether model-update age is more informative than elapsed wall-clock or stream time.

Do not implement a new learned uncertainty model or tune a complex freshness function.

## 6. Offline matching-decision reconstruction

Keep the existing matching objective, balanced constraint and switching penalty.

At saved states, reconstruct the estimated costs of all six possible parent-workload ownership maps using each candidate estimator.

Preserve the exact version-pointer semantics and incumbent ownership state.

Use only information available at the respective decision time. In particular, do not use a post-update assessment to evaluate a pre-update allocation decision unless it is explicitly treated as a decision for the next round.

Compare:

- Selected ownership maps.
- Agreement with the actual EMA-based allocation.
- Changes in the selected current-task recipient.
- Estimated map-cost differences.
- Reference map costs from independent evaluator probes.
- Assignment-cost regret against the evaluator-optimal balanced map using the same switching penalty.

The evaluator-optimal map is a diagnostic of the current assignment objective, not an optimal long-horizon learning policy.

Do not infer improved future learning from improved same-state assignment cost.

No counterfactual parameter update or new training trajectory is authorized.

## 7. Evaluation and resource requirements

Retain the six environments as the independent units.

Average initializations appropriately and report all environment-level results.

Separate SGD and A-GEM findings.

Keep causal evidence, evaluator data and retrospective diagnostics distinct.

Retain the 14,336-byte evidence/state allowance for any proposed deployable estimator. Count all additional persistent statistics and assessment computation.

Use the existing CPU-first workflow and the 7,200 CPU-second ceiling.

No memory expansion, buffer-size sweep, threshold tuning or benchmark modification is authorized.

## 8. Independent methodological check

The Stage 5A specification uses learning rate .03 and matching switch cost .1, whereas Stages 2–3 used .1 and .03 respectively. Stage 5A also changes the EMA scoring source.

Document the exact provenance and implications of these settings. Do not silently treat the new benchmark results as controlled comparisons against Stages 2–3.

No retraining or hyperparameter correction is authorized under this offline follow-up.

## 9. Decision criteria

Establish practical criteria prospectively for whether comparative or hybrid state estimation supplies meaningful additional information.

Distinguish estimation quality, decision agreement, computational cost and potential policy value.

If the hybrid improves dormant competence estimates but does not improve relative ranking or assignment decisions, do not recommend deployment solely on the basis of lower estimation MAE.

If comparative estimation improves ranking and assignment-cost diagnostics consistently across environments, propose a small independently evaluated future policy experiment for review.

If the findings are weak, inconsistent or excessively costly, retain EMA as the working M2 estimator and close this particular small-buffer M4 investigation.

Do not initiate another estimator sweep.

## 10. Research direction after this study

Regardless of the result, reassess which independently motivated research question deserves priority next:

- Flexible or capacity-aware M2 allocation.
- Selective knowledge protection.
- M5 adaptation.
- Fixed-capacity compositional expert architecture.

Do not make passive retention transfer a mandatory prerequisite for all other architectural investigations.

Keep Stage 4B deferred unless its separate feasibility and verification requirements are satisfied.

## 11. Deliverables and authorization

Create an isolated Stage 5A.1 research package containing:

- Mathematical specification.
- Comparative competence analysis.
- Hybrid estimator analysis.
- Freshness and model-revision diagnostics.
- Same-state matching reconstruction.
- Resource accounting.
- Independent recommendation.

Preserve all previous files and results.

No new neural training, M2 policy changes, M3 modifications, responsibility transfers, learned routers, expert expansion, world-model experiments or GAUSE v5 release are authorized.

Publish the completed offline analysis and update the progress documentation honestly.

Then stop for review.

The objective is to determine whether our existing evidence can provide better comparative decision information, rather than repeatedly trying to obtain absolute competence certificates from insufficient historical samples.