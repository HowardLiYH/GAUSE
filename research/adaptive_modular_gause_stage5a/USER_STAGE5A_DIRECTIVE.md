# Adaptive Modular GAUSE — Stage 5A: Functional Expert State Feasibility

I have reviewed the completed Stage 4A.1 design at commit `da90578774a774f6261acf16596d4c6a8527b9e3`.

I agree with the recommendation to prioritize Option C: functional expert state and version-consistent capability verification.

I approve a bounded implementation and initial empirical feasibility investigation of M4, subject to the following refinements.

## 1. Research decision

The Adaptive Modular GAUSE conceptual architecture remains our long-term research blueprint.

Our current working components are:

- M2: adaptive balanced matching.
- M3: provisional A-GEM-protected SGD.
- Ordinary SGD: essential reference update mechanism.
- Prediction serving: causal EMA-based expert selection.
- M4: historical competence estimates, now requiring systematic improvement.
- Retention responsibility: historical-recipient proxy.
- M5: not finalized.

Stage 4A established that passive responsibility-transfer opportunities are absent in the sampled matching states under the specified requirements.

Stage 4A.1 establishes a proposed alternative problem and information contract, not empirical evidence that the mechanism works.

Preserve all these distinctions.

Do not launch Stage 4B.

## 2. Scientific objective

The immediate research question is:

Can a resource-constrained learning population accurately and causally estimate what its experts currently know, including dormant and version-specific capabilities?

We want to investigate:

- Current competence.
- Historical competence.
- Evidence uncertainty.
- Evidence freshness.
- Model-assessment freshness.
- Capability version identity.
- Adequacy and inadequacy.
- Unobserved and insufficiently supported capabilities.
- Population capability versus causal retrieval.

M4 should be useful independently of whether passive responsibility transfer eventually proves feasible.

Do not require an incumbent-substitute pair or a potential handover before evaluating individual expert competence.

## 3. Preserve the original benchmark

Retain the original four-task synthetic neural benchmark and all its completed experimental findings.

Implement the recurring versioned calibration benchmark as a separate environment.

Use the equations in Stage 4A.1 PROBLEM_SPECIFICATION.md without changing their coefficients in response to learning outcomes.

The new benchmark contains:

- A0: original calibration.
- B and C: related calibrations sharing underlying response structure.
- D: a different response.
- A1: updated calibration recombining familiar components.

Use the proposed twelve-visit schedule and 100 updates per visit.

Retain:

- Twelve-dimensional model inputs.
- Two independent width-16 tanh experts.
- 448 total trainable parameters.
- Explicit version context available before prediction.
- Fixed model capacity.
- One committed parameter update per round.
- No latent generator features or future observations supplied to the algorithm.

All comparison arms receive exactly the same observable version information.

This is an additional synthetic benchmark motivated by reusable calibration capabilities. Do not describe it as real sensor validation or a world-model/control experiment.

## 4. Preserve a common training foundation

Use adaptive balanced matching with both:

1. Ordinary SGD.
2. Historical-recipient-based A-GEM.

Retain four-parent-workload ownership in matching, with two workloads assigned to each expert.

Explicitly specify how version-indexed competence estimates enter parent-workload assignment.

Document the timing of the most-recent-version pointers.

Prediction serving and training allocation remain different decisions.

Historical protection membership must distinguish A0 from A1, so A0 can be inactive while A1 is active.

Do not implement unbalanced matching or a new M2 score during this initial feasibility study.

Acknowledge that the hard balanced prior may become less suitable in this new environment.

## 5. Resolve the feedback contract before implementation

The historical implementation uses pre-update current-training losses to update the causal EMA.

Stage 4A.1 proposes splitting the separate quality batch into eight scoring, four discovery and four audit examples.

Specify the precise revised timing before implementing the study:

1. Which data are observable before prediction.
2. Which EMA is used for prediction serving.
3. When current targets become available.
4. Which data update allocation loss estimates.
5. Whether scoring losses are pre-update or post-update.
6. Which experts are scored.
7. When matching selects the learning recipient.
8. When the selected expert receives its update.
9. When replay and assessment buckets are updated.

All relevant arms must receive the same information allowance.

Do not silently change historical EMA semantics or claim exact parity if the scoring source changes.

Count all additional expert evaluations.

## 6. Implement version-consistent evidence storage

Use the proposed five capability buckets.

Every stored observation must have a known capability identifier, version provenance, data channel and timestamp.

Data from A1 must never overwrite A0 evidence.

A subsequent A0 observation refreshes only its own bucket.

Unknown or ambiguous context must remain unknown and must not produce version-certified evidence.

Use the proposed fixed-byte layout:

- Five capabilities × seven replay examples.
- Five capabilities × sixteen assessment examples.
- 1,456 bytes of version, verification, routing and manager metadata.
- Total evidence/state allowance: 14,336 bytes.

Verify actual packed-array storage rather than relying solely on theoretical byte counts.

Account for additional engine state, model parameters, temporary computation and process overhead separately.

Do not allocate unbounded histories or hidden caches.

If a new field does not fit the reserved metadata, revise and document the layout before execution.

Do not enlarge the memory budget.

## 7. Implement a functional expert-state ledger

For every expert i and capability s, distinguish:

A. Historical EMA competence C_(i,s).

B. Current reassessed competence Lhat_(i,s).

C. Descriptive uncertainty of the assessment.

D. Number of distinct assessment observations.

E. Time since the relevant data were observed.

F. Time since the current model was assessed.

G. Number of parameter updates since the last assessment.

H. Capability-version identifier and evidence revision.

I. Assessment or verification status.

The state should distinguish:

- Adequate estimate.
- Inadequate estimate.
- Uncertain.
- Stale.
- Insufficient evidence.
- Version unknown.
- Unobserved.

Population-level uncovered status should be separate from individual expert competence status.

Do not treat an ownership assignment as evidence of capability.

Do not treat an old verification result as a certificate that survives arbitrary subsequent parameter updates.

Use model revisions to identify when previously assessed weights differ from current weights.

## 8. Compare information estimators on identical trajectories

This is the principal refinement to the proposed study.

Compare:

### Estimator A: Historical EMA

Use the inherited version-indexed EMA without historical reassessment.

### Estimator B: Current discovery assessment

Evaluate current expert parameters on the stored discovery-assessment examples.

### Estimator C: Freshness-aware assessment

Use the same discovery evidence, with explicit model-update age, observation age and uncertainty diagnostics.

Any deferral rule must be defined before the experiment.

### Estimator D: Audit-assisted assessment

Use discovery evidence to form a candidate declaration and the withheld audit block to check it.

Keep audit evidence separate from training, allocation and discovery-based selection.

These estimators should be evaluated as observers on identical underlying model trajectories.

Do not allow one estimator's declaration to affect subsequent parameter updates, matching or prediction routing.

The only changes to the baseline learner are the common version and evidence-storage interface required by the new benchmark.

This allows a direct comparison of information quality without introducing a new allocation-policy confound.

## 9. Mathematical and statistical requirements

For historical assessment, use current model parameters and correctly indexed observed targets:

Lhat_(i,s) = mean squared prediction error on the assessment examples.

Consider descriptive sample variance and estimated standard error.

Distinguish empirical uncertainty statistics from valid distribution-level confidence bounds.

The loss is unbounded, stored samples can be reused, and model states can depend on past learning history.

Do not claim rigorous safety certification from naive independent-sample confidence intervals.

Keep the primary adequacy threshold at 50% of the causal zero-predictor reference.

Retain 25% and 75% as fixed diagnostic sensitivities.

Do not choose a threshold after examining results.

Predefine the individual competence-declaration rule independently from the more restrictive future joint handover rule.

## 10. Audit evidence contract

Retain eight discovery examples and eight audit examples per capability.

An audit block can be used once as fresh evidence for a defined decision.

After use, mark it consumed.

A later decision cannot treat those examples as a fresh independent audit.

Define whether one audit query jointly assesses both experts, and account for it consistently.

Replace an audit block only using newly observed examples of the same capability.

No dormant task receives free additional audit observations.

Record:

- Number of eligible assessment checks.
- Number of discovery declarations.
- Number of available audit blocks.
- Number of consumed blocks.
- Number of deferred decisions.
- Time until fresh audit evidence becomes available.

A method that makes few false declarations by almost always deferring must not automatically be declared successful.

Report accuracy and coverage jointly.

## 11. Bounded empirical design

Authorize the proposed 24 development trajectories:

- Six fresh independent environments.
- Two initializations.
- Matching plus SGD.
- Matching plus A-GEM.

Use the exact new versioned calibration environment.

Audit all previously used seeds.

Lock the environment-generation procedure, seed selection, model configuration, assessment rules and practical readiness criteria before running the trajectories.

Do not tune the new environment, assessment thresholds or memory split using the observed results.

Treat these as development feasibility trajectories, not a confirmatory algorithm-superiority study.

No large reporting experiment is authorized.

## 12. Evaluation

Use independent evaluator-only probes to assess the quality of causal competence estimates.

These probes must never enter training, replay, matching, prediction routing or capability verification.

Measure the following for each estimator:

- Mean absolute loss-estimation error.
- Signed estimation bias.
- Error by capability.
- Error by expert.
- Error by observation age.
- Error by model-update age.
- False adequate declarations.
- Missed adequate capabilities.
- Incorrect inadequate declarations.
- Uncertainty and deferral rates.
- Declaration coverage.
- Audit availability and exhaustion.
- Disagreement between discovery and audit.
- Performance on dormant capabilities.
- Old-A versus new-A evidence correctness.

Report the full adequacy confusion table, including uncertain and unobserved cases.

For positive declarations, report:

False-declaration fraction = false adequate declarations / all adequate declarations.

For independently adequate eligible states, report:

Detection fraction = correctly declared adequate states / independently adequate eligible states.

Report both denominators explicitly.

An absent denominator is undefined or insufficient evidence, not perfect performance.

Separate independently adequate reference states from the operational predictions of the M4 estimator.

Compare EMA and historical reassessment at the same evaluation states.

Do not treat repeated checkpoints as independent environmental replications.

## 13. Development readiness gates

Retain the proposed Stage 4A.1 readiness criteria after reviewing their exact implementation:

- Zero wrong-version evidence insertions.
- Zero evaluator leakage.
- Zero overwritten required-version buckets.
- Zero memory-budget violations.
- At least twenty meaningful model-capability assessment opportunities in at least four of six environments.
- Both adequate and inadequate reference states represented.
- False-adequacy fraction no greater than 10% at the primary threshold, with adequate denominators.
- Detection of at least 50% of independently adequate eligible states in the required environment-level coverage.
- No version-specific verified claim on unknown-context queries.
- Sufficient fresh audit evidence to meaningfully assess the proposed verification process.

Clarify whether the numerical declaration gates apply per environment and how they interact with abstention.

Lock the final definitions prospectively.

These are development feasibility criteria, not statistical safety guarantees.

Do not relax them to obtain a pass.

## 14. Version-specific learning and retrieval diagnostics

Measure:

- Old-A and new-A capability loss separately.
- Their zero-shot recurrence performance.
- Causal served loss.
- Best available population capability.
- Serving gap.
- Forgetting of previously acquired versions.
- Learning progress on the updated version.

The visible context resolves version identification under the specified benchmark assumption.

It does not establish that the correct expert retains the capability or that prediction serving retrieves it.

Retain the evaluator-only fixed-state unknown-context diagnostic proposed in Stage 4A.1.

Do not implement a new latent-regime inference algorithm.

## 15. Resource accounting and implementation verification

Use the CPU-first workflow.

Retain the 7,200 CPU-second ceiling, including tests, profiling, failed attempts, model trajectories, diagnostics and analysis.

Use at most two workers with one numerical-library thread each.

Verify:

- Exact model parameter count.
- Exact packed evidence byte count.
- Causal timestamps.
- Version separation.
- Discovery/audit separation.
- Audit consumption and refresh.
- No evaluator access.
- Observer noninterference.
- Correct pre-target serving.
- Correct pre-update and post-update scoring semantics.
- Matching ownership constraints.
- A-GEM projection correctness.
- Checkpoint reproducibility.
- Finite model states.
- Accurate resource counters.

Run a bounded profile and lock the implementation before the development trajectories.

Do not weaken the information contract to meet a runtime target.

## 16. Interpretation of outcomes

If reassessment improves on EMA and the reliability/coverage criteria are met, recommend a later bounded M4 policy experiment.

If historical reassessment is informative but audit availability is insufficient, distinguish state-estimation usefulness from transfer-verification feasibility.

If uncertainty mechanisms reduce false declarations by excessive deferral, report the accuracy-coverage trade-off.

If the fixed memory budget prevents reliable assessment, document the resulting information limitation rather than increasing memory or tuning the benchmark.

If version-consistent assessment succeeds but adequate substitute experts remain rare, retain M4 as an independently useful candidate while deferring passive transfer.

Do not treat successful M4 state estimation as evidence of better M2 allocation, M3 protection or overall continual-learning performance until those interventions are tested separately.

## 17. Deliverables

Create a separate Stage 5A research directory.

Produce:

- Full functional-state specification.
- Mathematical formulation.
- Exact data and causal timing contract.
- Byte-level memory specification.
- Implemented and verified benchmark generator.
- Estimator implementations.
- Tests and profiling records.
- Source and configuration locks.
- Raw development trajectories.
- Paired estimator-comparison tables.
- Accuracy-coverage and uncertainty analyses.
- Version-specific retention results.
- Resource accounting.
- Final report and independent recommendation.

Update the root README and progress checklists honestly.

Preserve all previous results and implementations.

## 18. Authorization boundary

You are authorized to implement the new benchmark and functional-state observers, perform verification and execute the bounded 24-trajectory M4 feasibility study.

You are not authorized to:

- Execute Stage 4B.
- Transfer retention responsibilities.
- Develop backups through migration or distillation.
- Change the matching objective.
- Implement unbalanced or uncertainty-aware allocation.
- Introduce new protection objectives.
- Tune affinity or replay hyperparameters.
- Implement learned routing.
- Expand the expert population.
- Introduce shared-backbone or compositional architectures.
- Launch world-model or control experiments.
- Release GAUSE v5.

After completing Stage 5A, publish the verified package to GitHub main and stop.

Provide the exact commit hash, report and recommendation before beginning any subsequent mechanism development.

Our objective is to establish reliable functional information as the foundation for Adaptive Modular GAUSE, rather than adding another decision mechanism based on unverified estimates.