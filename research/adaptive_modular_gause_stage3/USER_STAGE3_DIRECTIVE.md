# Adaptive Modular GAUSE — Stage 3: Stable Learning Allocation

I have reviewed the completed Stage 2 investigation at commit `e646323d9cdd9839ad51b5e9e273a4ae1d936d13`.

I appreciate the complete implementation, verification, experimental documentation and honest preservation of negative and inconclusive results.

I have decided to continue the Adaptive Modular GAUSE research program.

Stage 2 did not establish a superior overall algorithm, but it demonstrated that knowledge protection changes the retention–adaptation trade-off and provided encouraging descriptive evidence for population-level parameter separation.

The overall conceptual architecture remains unchanged.

Our next objective is to investigate learning-assignment stability.

## 1. Interpretation of Stage 2

Preserve the following conclusions:

- Experience replay improves several important retention metrics but worsens average online prediction.
- Replay changes current-gradient weighting as well as introducing historical learning.
- A-GEM produces smaller, often favorable effects without the same degree of current-task interference.
- Neither A-GEM nor replay has established a universally superior protection mechanism.
- Protected GAUSE has not demonstrated a reliable overall advantage over protected matching.
- Population systems show favorable descriptive results against the capacity-matched monolith, but the complete success criteria are not met.
- Knowledge capability and causal retrieval can diverge.
- Historical training ownership is not equivalent to verified retention responsibility.
- The causal effect of learning-recipient switching remains unresolved.

Do not reinterpret the completed results as validation of Adaptive Modular GAUSE.

## 2. Stage 3 research objective

Investigate whether maintaining stable learning assignments over meaningful training intervals improves continual learning, and whether affinity-based competition provides additional value once learning continuity is controlled.

The central hypothesis is that reconsidering the learning recipient every minibatch may unnecessarily interrupt specialist development.

The prior experiments establish associations between switching and performance, but do not establish causation.

This stage should directly intervene on reassessment frequency while keeping the underlying allocation score and learning mechanism unchanged.

## 3. Proposed allocation policies

Compare five policies:

1. Continuous quality-gated GAUSE.
2. Persistent quality-gated GAUSE.
3. Continuous competence-only allocation.
4. Persistent competence-only allocation.
5. Existing adaptive balanced matching.

For the continuous policies, preserve the previous recipient-selection semantics.

For the persistent policies, use the same respective allocation rule at designated reassessment rounds.

Maintain the selected recipient during the intervening updates.

My initial proposal is a commitment interval of 10 updates.

Reassess immediately whenever an observed task transition occurs, then periodically within the current observed task visit.

Do not use future visit boundaries or privileged drift information.

The commitment interval should be fixed before reporting. Do not conduct a broad interval sweep.

Please independently evaluate whether this intervention provides a scientifically interpretable comparison.

## 4. Important distinction concerning the quality gate

For persistent gated GAUSE, the original quality guarantee applies when the recipient is selected at a reassessment round.

It may not remain satisfied on subsequent rounds during the commitment interval.

Do not claim that the original quality-gate guarantee holds throughout the interval.

Record:

- Current quality of the committed learner.
- Maximum available current quality.
- Quality shortfall.
- Frequency and magnitude of hypothetical quality-gate violations.
- How often the continuous policy would have selected a different learner.

Continue updating the original affinity state using the actual committed learner and the inherited post-update quality measurement.

This keeps the competition score and affinity update unchanged while intervening on the frequency at which their information changes learning assignment.

## 5. Learning-update factor

Evaluate all five allocation policies with:

- Ordinary SGD.
- A-GEM.

Retain both because Stage 2 did not conclusively establish A-GEM as the preferred update method.

Use the exact existing Stage 2 implementations.

Keep the historical protection-set rule, FIFO memory, sampling procedure, learning rate, clipping convention and independent assessment contract unchanged.

Do not introduce dynamic retention responsibility, new replay weights, new gradient constraints or new affinity updates.

Experience replay remains a historical Stage 2 comparison and a potential future sensitivity investigation.

## 6. Experimental matrix and independent environments

The proposed experiment contains five allocation policies and two update mechanisms, yielding ten configurations.

I recommend increasing independent environmental coverage to twelve fresh environments, with four environments per hidden task-pairing stratum.

Use:

- Twelve independent environments.
- Two initializations.
- Both unchanged and changed return conditions.
- Ten configurations.

This produces 480 reporting trajectories.

Retain the existing synthetic generator, model sizes, total parameters, task sequence, 900 committed updates, current batch size and causal serving mechanism.

Select fresh seeds using the established metadata-only balancing procedure.

Audit all previously used development and reporting seeds.

No model outcome may influence environment acceptance.

Use the established shared initial A-training protocol where appropriate.

If computational profiling identifies a serious resource constraint, explain it before changing the design. Do not sacrifice experimental validity merely to achieve the proposed run count.

## 7. Strong reference mechanisms

Retain adaptive matching exactly as implemented.

Do not remove its balanced assignment constraint or its switching penalty.

Competence-only allocation is essential because improving gated GAUSE through persistence would not by itself establish that affinity contributes value.

Compare persistent GAUSE with persistent competence-only under the same reassessment schedule.

Historical monolith results remain informative, but this stage does not establish new population-versus-monolith claims unless a corresponding fresh comparison is separately authorized.

## 8. Causal and resource requirements

Preserve:

- Causal prediction serving before target observation.
- Identical allowed current feedback.
- The existing independent quality-assessment batch.
- The same historical-memory allowance.
- The same committed learning opportunities.
- Equivalent model parameter budgets.
- Independent evaluator-only samples.
- Persistent learner identities and seeded tie rules.
- Reproducible random tapes.
- Historical artifact preservation.

Persistent policies may still evaluate all learners for diagnostic parity. Distinguish diagnostics from computation genuinely required for deployment.

Report total native forward/backward work, memory, assignment computation, CPU time and observer costs separately.

Do not claim equal native computation merely because the systems commit the same number of updates.

## 9. Primary comparisons

Predefine a small number of scientifically central contrasts rather than treating every possible pairwise comparison as a primary hypothesis.

The most important contrasts should establish:

A. Effect of persistence within quality-gated GAUSE.

B. Effect of persistence within competence-only allocation.

C. Incremental value of affinity-based competition under the same persistent allocation schedule.

D. Performance of persistent gated GAUSE relative to matching under the same update rule.

E. Interaction between assignment persistence and A-GEM protection.

Where relevant, report condition-specific effects and absolute performance.

For example, define the stability-by-protection interaction as:

I = (L_persistent,AGEM − L_continuous,AGEM) − (L_persistent,SGD − L_continuous,SGD).

A favorable interaction indicates that persistence benefits the protected system more strongly. It does not establish superiority over matching.

Predefine the statistical comparison family, practical effect sizes, multiple-comparison correction, retention guards and interpretation of inconclusive results.

Retain the existing 10% practical prediction-improvement criterion and protected-endpoint tolerance unless a separately justified prospective refinement is established.

Do not retroactively change the criteria from Stage 2.

## 10. Evaluation

Retain the established measurements:

- Causal pre-update prediction MSE.
- Initial acquisition performance.
- Zero-shot return performance.
- Changed-task recovery.
- Dormant-task retention.
- Population capability and actual served performance.
- Serving gaps.
- Local interference and positive transfer.
- Task grouping.
- Resource consumption.

Add stability-specific diagnostics:

- Within-visit recipient switches.
- Between-visit recipient changes.
- Assignment duration distribution.
- Reassessment frequency.
- Quality and score changes during commitment.
- Counterfactual continuous-policy winner.
- Learning improvement accumulated over each commitment interval.
- Whether switching is associated with improved subsequent performance.
- Whether persistent assignments delay necessary adaptation.
- Gradient conflict and retained gradient energy.

Counterfactual same-state decisions must not be interpreted as alternative full trajectories.

## 11. Secondary offline analysis

Using the existing Stage 2 results, investigate:

- Whether replay's current-learning sacrifice is associated with the changed current-gradient weighting.
- Whether A-GEM's retention improvements are concentrated in particular phases or environments.
- Cases where best-available capability improves while served performance deteriorates.
- How often apparently redundant capabilities are both genuinely competent.
- Whether historical protection ownership corresponds to the expert that actually retains the capability.

These are diagnostic analyses. They do not authorize a new replay sweep, serving modification or responsibility-transfer experiment.

## 12. Interpretation of outcomes

If persistence improves both gated and competence-only systems, identify the benefit as assignment stability rather than automatically crediting GAUSE affinity.

If persistent gated GAUSE improves on persistent competence-only and matching under the combined criteria, this supplies evidence for further investigation of affinity-based learning allocation.

If matching remains preferable, retain matching as the working foundation for subsequent Adaptive Modular GAUSE experiments.

If persistence improves stationary learning but harms changed-task adaptation, investigate more selective reassessment in a future authorized stage.

Do not interpret failure of a practical threshold or a wide interval as proof of equivalence.

## 13. Future research boundary

Our longer-term roadmap remains:

- Stage 4: Population-aware retention protection and transferable responsibility.
- Stage 5: Functional expert state, capacity and trainability.
- Stage 6: Drift response and selective plasticity renewal.
- Stage 7: Finite-capacity modular architectures.
- Stage 8: Applicable M1 investigation and M6 integration.
- Stage 9: Independent validation and mathematical theory.

I remain particularly interested in transferable retention responsibility as a candidate population-specific contribution.

However, its implementation is not authorized in this stage.

## 14. Execution authorization

You are authorized to:

1. Independently review this proposed Stage 3 design.
2. Resolve any important methodological limitations.
3. Prepare mathematical documentation and a locked experimental protocol.
4. Implement the isolated assignment-persistence intervention.
5. Verify baseline equivalence, causal timing and checkpoint reproducibility.
6. Conduct bounded development preflight and profiling.
7. Execute the proposed reporting experiment if scientifically sound and within budget.
8. Analyze and document all findings.

Retain the two-CPU-hour ceiling of 7,200 CPU-seconds.

Preserve all completed historical and Stage 2 artifacts.

Use separate research files and a clearly identifiable Stage 3 implementation.

Produce raw results, verification tests, protocol/source locks, factorial comparisons, uncertainty intervals, diagnostic analyses, resource tables and figures.

Update the repository's README and detailed progress checklist only after work is verified as complete.

Publish the verified Stage 3 package to GitHub main, provide the exact final commit and stop.

Do not automatically begin Stage 4, affinity sweeps, plasticity renewal, new routers, responsibility transfer or downstream world-model/control experiments.

Our objective remains the rigorous development of a resource-constrained adaptive learning population, rather than making the original GAUSE mechanism win at all costs.