# Adaptive Modular GAUSE — Stage 7A: DeepSeekMoE-Inspired Modular Continual Learning

I have reviewed the completed Stage 6B investigation at commit `4de5214f23fd9ad3996d981a5a88b9809d25a837`.

I agree that the standalone gradient-protection branch is concluded.

GEM successfully eliminates sampled individual gradient violations but does not establish the required A1 retention repair. Preserve all positive and negative findings.

We will now advance to our next major research milestone: substantive MoE-inspired architectural development.

## 1. Research direction

Our objective is to investigate whether a fixed-capacity population of reusable neural modules can achieve better continual learning than independent whole-network experts.

We are particularly interested in:

- Fine-grained expert segmentation.
- Dedicated shared experts.
- Sparse expert combinations.
- Compositional knowledge reuse.
- Functional specialization.
- Selective protection of shared and specialized knowledge.
- Learning under recurring and non-stationary capabilities.

Do not merely add MoE terminology or citations to the existing GAUSE allocator.

Stage 7A must eventually implement and experimentally compare actual composed neural architectures.

## 2. Primary literature foundations

Use the following papers as substantive architectural references:

1. DeepSeekMoE — https://arxiv.org/abs/2401.06066
2. Sparsely-Gated MoE — https://arxiv.org/abs/1701.06538
3. Mixtral — https://arxiv.org/abs/2401.04088
4. Switch Transformer — https://arxiv.org/abs/2101.03961
5. Theory on Mixture-of-Experts in Continual Learning — https://arxiv.org/abs/2406.16437

DeepSeekMoE is our principal architectural inspiration, particularly its fine-grained expert segmentation and shared-expert isolation.

Retain the previously reviewed continual-learning literature, including SAME, PRISM, GRAPA, MoRAM, HAT and related modular protection approaches.

Specify exactly which mathematical or architectural mechanism is borrowed from each relevant paper and how our adaptation differs from the original method.

Do not claim novelty solely from combining DeepSeekMoE and established continual-learning methods.

## 3. Required architectural comparisons

Preserve the four previously requested architectures:

A. Width-32 monolithic network.

B. Two independent width-16 experts.

C. Four width-8 experts with two selected modules contributing to the prediction.

D. One width-8 shared expert and three width-8 routed experts, with the shared expert and one routed expert contributing to each prediction.

All four use 448 expert parameters under the existing scalar-output parameterization.

I additionally propose two controls:

E. The preserved nonempty matching architecture with two width-16 experts.

F. A two-width-16, top-1 control using the same path-selection principle proposed for the new modular architectures.

The purpose of E is to retain the strongest observed flexible-allocation prediction comparator.

The purpose of F is to separate architecture differences from routing-policy differences.

Review whether these six configurations provide a sufficiently identifiable and resource-feasible comparison.

If the direct shared-versus-fine-grained comparison is confounded by different numbers of available routes, consider a matched-route-count ablation in the design review. Do not automatically expand the experimental matrix without justification.

## 4. Mathematical architecture specification

Define each module as a width-h scalar-output neural function using the existing twelve-dimensional observed input.

For the four-width-8 architecture, investigate:

f(x) = f_i(x) + f_j(x),

where the selected pair is one of six allowed combinations.

For the shared-expert architecture, investigate:

f(x) = f_shared(x) + f_i(x),

where one of three routed modules is selected.

These are proposed additive composition rules.

Review whether fixed scaling or alternative initialization is needed to match initial output and gradient scales.

In particular, do not independently initialize two width-8 outputs using ordinary width-8 output scaling and then silently add them if this changes the variance relative to a width-16 predictor.

Specify:

- Hidden-weight initialization.
- Output-weight initialization.
- Module-composition scaling.
- Random-seed coupling across architectures.
- Gradient calculation.
- Active parameter count.
- Function-class differences.
- Whether any learned gate weights or additional heads are necessary.

Initially favor additive composition without a new trainable output head.

All additional parameters must be explicitly counted.

## 5. Causal activation and learning allocation

Do not immediately implement a sophisticated learned router.

For the first architecture comparison, investigate a simple causal context-indexed route selector based on EMA estimates of composed-path losses.

The proposed route sets are:

- One route for the monolith.
- Two routes for the whole-expert population.
- Six possible two-module routes for the fine-grained architecture.
- Three shared-plus-routed paths for the shared-expert architecture.

Evaluate the loss of a complete composed path, rather than treating individual module losses as sufficient indicators of complementarity.

Define separate decisions for:

1. Prediction-time activation before observing the current target.
2. Training-path selection after receiving permitted current feedback.
3. Parameter blocks that receive committed updates.
4. Historical dependencies requiring protection.

Retain the established distinction between serving and learning allocation.

For the new architectures, explicitly define whether routing is indexed by parent workload, capability version or another observed context.

Preserve a comparable routing contract across the routing-matched whole-expert control and modular architectures.

Do not provide true latent components, hidden family membership, future capability identities or evaluator losses to the router.

Do not introduce learned gating, noisy gating, auxiliary load-balancing losses or new affinity mechanisms into this initial comparison unless separately justified and approved.

## 6. Common initial acquisition

Retain the existing benchmark's initial 100-update A0 acquisition as a controlled learning phase where scientifically appropriate.

Specify which initial expert or module combination receives those updates.

Use matched initialization streams and active-width checks.

Do not claim byte-identical acquisition states across architectures when their parameterization or active computation differs.

Do not use hidden family structure to initialize preferred routes.

## 7. Learning execution and protection

Use ordinary SGD and A-GEM as the initial protection comparison methods.

GEM remains a preserved comparator from the completed standalone investigation; it is not our preferred default method.

For a composed prediction, calculate the gradient of the complete prediction loss with respect to the activated parameter blocks.

Define one committed joint update per round, explicitly recording which blocks change.

Do not assume that one optimizer call represents equal learning work across architectures.

For A-GEM, define protected historical capabilities through their actual historical module dependencies.

For example:

Capability A depends on shared module S and routed module E1.

Capability B depends on shared module S and routed module E2.

When learning B, historical A protection can constrain the shared parameter block while leaving E2 unconstrained by A.

Form the historical gradient of the complete historical prediction function, restricted to parameter blocks that may change during the current update.

Clearly specify:

- How historical routes are recorded.
- Whether replay uses the historical route or a current causal route.
- How dependencies are established and refreshed.
- Which inactive capabilities overlap the active parameter blocks.
- How historical gradients are aggregated.
- How replay samples are selected.
- What happens when no historical capability overlaps the active blocks.
- How route changes can cause retrieval failure even when old parameters survive.

A possible initial protection rule is to preserve the historical route that received the majority of the final fifty updates of a completed capability visit, extending the existing historical-recipient proxy to composed paths.

Review this rule and its limitations before implementation.

A shared module is not an independently redundant backup.

Do not introduce dynamic responsibility transfer, migration, module resetting or new gradient-protection sweeps.

## 8. Fixed-resource contract

Retain the existing calibration benchmark and its fixed resource motivation.

The model budget is 448 expert parameters. For every architecture separately count:

- Expert weights.
- Router and head weights.
- Route-specific EMA statistics.
- Historical route identifiers.
- Protection-dependency metadata.
- Optimizer state.
- Stored replay and assessment examples.
- Temporary activations and gradient arrays.
- Forward and backward computation.
- Route-scoring work.
- CPU time and peak RSS.

The existing evidence/manager payload is 14,336 bytes.

The new route tables and dependency metadata must be counted within an explicit common resource contract.

Investigate whether the existing reserved fields are sufficient.

If they are not, propose a prospectively specified equal-budget memory layout. Do not silently reduce replay capacity in only one candidate or grant new architectures extra state for free.

Equal expert-parameter counts alone do not establish resource equality.

If the scoring policy evaluates all possible routes, account for that cost honestly. A module may be evaluated once and its output reused across combinations, but this does not mean that evaluating candidate paths is free.

Distinguish nominal sparse prediction cost from actual learning and scoring cost.

## 9. Benchmark

Use the existing recurring versioned calibration benchmark as the primary initial testbed.

Preserve the exact functions for A0, A1, B, C and D, observed version tokens, noise model and twelve-visit schedule.

Retain separate old-version and new-version evaluation.

The architecture must discover useful combinations without receiving the true latent functions.

Do not change the generator or task coefficients to favor MoE.

Do not launch additional real-data or world-model experiments in this first stage.

The original balanced neural benchmark remains a possible later robustness reference.

## 10. Proposed empirical matrix

An initial candidate design is:

- Six architecture/routing configurations.
- SGD and A-GEM.
- Twelve fresh independent environments.
- Two initializations.

This yields 288 proposed trajectories.

This is a design proposal, not authorization to execute reporting.

Review whether all configurations are necessary, scientifically distinguishable and feasible under the fixed CPU budget.

Do not reduce the comparison to only a weak monolith and a favored DeepSeekMoE-inspired candidate.

Prepare a prospective seed audit and resource estimate.

No reporting environment may be selected according to observed model performance.

## 11. Evaluation

Retain existing causal prediction and version-specific retention endpoints.

Measure:

- Overall causal prediction MSE.
- A0 and A1 acquisition, recurrence and final performance.
- B/C/D acquisition and retention.
- Positive and negative transfer.
- Population-best available capability.
- Causal retrieval and serving gaps.
- Expert and module utilization.
- Route usage and switching.
- Learning opportunities per module.
- Shared-module interference.
- Routed-module interference.
- Stored and active parameter counts.
- Actual computational cost.

For modular architectures, define population-best capability as the minimum evaluator loss over the architecture's allowable complete prediction paths.

Do not treat an individual residual module as a complete predictor when its intended function is compositional.

Additionally measure whether modules contribute usefully across multiple capabilities.

Use carefully defined module-removal or frozen-state ablations where appropriate, while distinguishing dependence from semantic interpretation.

Do not claim that a module learned a particular latent function solely from its usage frequency or correlation.

## 12. Statistical decision criteria

Define a small prospective primary comparison family that addresses:

1. Fine-grained MoE versus routing-matched whole experts.
2. Shared-plus-routed MoE versus ordinary fine-grained MoE.
3. Modular architectures versus the established balanced reference.
4. Modular architectures versus the promising nonempty reference.

Identify which comparisons are architecture comparisons and which are end-to-end system comparisons.

Preserve environment-level inference, paired initializations, uncertainty intervals, multiplicity correction and retention guards.

Consider both a prediction-led benefit criterion and a prospectively specified retention-led criterion.

Retain all twenty versioned retention endpoints.

Do not claim overall improvement solely because one architecture provides better prediction while forgetting an important historical version.

Report all positive, negative and mixed outcomes.

## 13. Verification plan

Prepare tests for:

- Exact parameter counts.
- Correct output composition.
- Analytical gradients versus finite differences.
- Initialization and output scaling.
- Route enumeration and causal activation.
- Deterministic tie handling.
- Correct active-block updates.
- Zero updates to inactive parameter blocks.
- Historical route and dependency consistency.
- Replay-gradient restriction to eligible blocks.
- A-GEM projection.
- Version isolation.
- No evaluator leakage.
- Checkpoint continuation.
- Matched baseline behavior.
- Actual resource counters.

Include a bounded preflight and conservative resource gate before any eventual reporting experiment.

## 14. Research scope and stopping rules

The standalone M2, M3 and M4 optimization branches remain closed for now.

Do not reopen:

- Affinity tuning.
- EMA estimator sweeps.
- GEM variants.
- Soft-gradient constraints.
- Replay-weight sweeps.
- Passive responsibility transfer.
- Active migration.

Stage 7A concerns substantive architectural development.

Learned sparse routing is reserved for a possible Stage 7B, following evaluation of the initial architectures.

Do not release GAUSE v5 or claim a validated novel method before obtaining the necessary evidence.

## 15. Current authorization

You are now authorized to prepare the implementation-ready Stage 7A architecture design, mathematical specification, resource contract, experimental matrix and locked-protocol proposal.

This should be a concrete engineering and scientific specification, not another broad literature review.

Do not yet launch new neural training or reporting experiments.

Resolve the outstanding composition, routing, protection, initialization and resource-accounting decisions.

Publish the proposed Stage 7A protocol to GitHub, update the roadmap and checklist, and provide your independent methodological assessment.

Stop for final protocol approval.

Following that approval, our next action should be actual MoE implementation and testing, rather than additional detours through the historical architecture.

DeepSeekMoE-inspired fine-grained and shared experts are now our central architectural research priority.