# Adaptive Modular GAUSE — Research Architecture, Mechanism Development and Implementation Plan

## 1. Research decision and overall objective

I have decided to continue developing GAUSE through a substantially revised, literature-driven research architecture.

Our previous GAUSE investigation produced valuable mathematical and experimental findings, but it concentrated heavily on winner selection, affinity-based competition and alternative learning-allocation objectives.

We established that:

- Specialization Index concentration does not necessarily demonstrate functional specialization.
- Original GAUSE can structurally exclude competent specialists from learning related tasks.
- Current prediction competence does not necessarily indicate which learner should receive an update.
- Accurate one-step interference estimation does not necessarily produce good long-term learning allocation.
- Ordinary adaptive matching outperformed the tested interference-aware mechanisms, including the privileged-information variant.
- Frequent recipient switching may contribute to inefficient learning, although its causal effect has not been isolated.
- Correct task grouping does not guarantee knowledge retention.
- The original M3, M4, M5 and mechanism-integration questions remain insufficiently investigated.

These findings should be preserved rather than discarded.

However, I do not believe we should conclude that the broader population-learning architecture is ineffective simply because the investigated winner-selection mechanisms failed.

Following extensive literature investigation and independent reviews, I would like to establish a new research phase under the working name:

**Adaptive Modular GAUSE**

The overarching research question is:

> How can a fixed-capacity population dynamically distribute learning, knowledge retention and computational responsibilities to improve continual learning in non-stationary environments?

We should no longer assume that competitive exclusion, normalized affinity or specialization maximization must remain the central objectives.

Instead, specialization should emerge when it benefits population-level learning, retention, adaptation and resource efficiency.

Our three primary architectural pillars are:

1. Stable and compatibility-aware learning allocation.
2. Knowledge-protected expert updates.
3. Transferable population-level retention responsibilities.

These are research hypotheses, not validated algorithmic contributions.

---

# PART I — Preserve and understand the existing research

## 2. Repository inspection and preservation

Before making any changes, inspect the current GAUSE repository and its complete research history.

Repository:

https://github.com/HowardLiYH/GAUSE

Pay particular attention to:

- `research/neural_pilot/`
- `research/assignment_followup/`
- `research/quality_gate/`
- `research/interference_allocation/`
- `research/privileged_rollout/`
- `research/final_reassessment/`
- The earlier mechanism investigation and mathematical audits.
- Existing implementation tests, resource accounting, source locks and reproducibility infrastructure.
- The current public-facing README and research-status documentation.

Determine the exact current commit and identify the canonical implementations used in the completed controlled studies.

Do not silently treat historical GAUSE variants as identical. Different versions use different scoring, feedback and affinity-update semantics.

Preserve all existing:

- Algorithm implementations.
- Experimental configurations.
- Raw trajectories.
- Saved model parameters.
- Mathematical derivations.
- Positive, negative and inconclusive results.
- Verification records.
- Historical papers and documentation.

Establish a separate research directory, such as:

`research/adaptive_modular_gause/`

Keep the previous algorithm-development investigation recorded as a completed historical research phase.

The new investigation should extend the project without retroactively changing the interpretation of previous results.

---

## 3. Literature foundations

The architecture should be informed by the following research literature.

### 3.1 Primary architectural references

1. Theory on Mixture-of-Experts in Continual Learning — ICLR 2025  
   https://arxiv.org/abs/2406.16437

2. SAME: Stabilized Mixture-of-Experts for Multimodal Continual Instruction Tuning — ICML 2026  
   https://proceedings.mlr.press/v306/xie26v.html

3. GRAPA: Parameter-efficient Continual Learning for Enhancing Plasticity without Forgetting under Limited Model Capacity — CVPR 2026.

4. CaRE: Scaling Continual Learning to 300+ Tasks with Bi-Level Routing Mixture-of-Experts — ICML 2026  
   https://proceedings.mlr.press/v306/lou26c.html

5. MoRAM: Little By Little, Continual Learning via Incremental Mixture of Rank-1 Associative Memory Experts — ICML 2026  
   https://arxiv.org/abs/2506.21035

6. CARE-MoE: Conflict-Aware Routing-Guided Expert Mixture-of-Experts — Mathematics, 2026  
   https://www.mdpi.com/2227-7390/14/19/3557

7. Loss of Plasticity in Deep Continual Learning — Nature, 2024  
   https://www.nature.com/articles/s41586-024-07711-7

### 3.2 Additional priority architectural references

8. PRISM — Expert-specific interference protection in federated multimodal continual learning.  
   https://arxiv.org/abs/2605.01061

9. SEED: Divide and Not Forget — Selective expert training and collective inference.  
   https://arxiv.org/abs/2401.10191

10. CP-MoE — Transient experts, representational compatibility and parameter protection.  
    https://arxiv.org/abs/2605.20247

11. TRGP: Trust Region Gradient Projection — Knowledge protection and reuse.  
    https://arxiv.org/abs/2202.02931

12. HAT: Hard Attention to the Task — Parameter isolation and capacity allocation.  
    https://arxiv.org/abs/1801.01423

13. UPGD: Utility-based Perturbed Gradient Descent — Parameter utility, protection and plasticity.  
    https://arxiv.org/abs/2404.00781

14. CLS-ER: Learning Fast, Learning Slow — Separate working, plastic and stable learning states.  
    https://arxiv.org/abs/2201.12604

15. SEMA — Novelty-triggered modular expansion and reuse.  
    https://arxiv.org/abs/2403.18886

16. Predicting Plasticity in Deep Continual Learning — Task-dependent optimization readiness.  
    https://arxiv.org/abs/2605.09044

17. Benchmarking World Models for Continual Learning on Compositional Tasks — Reusable dynamics and compositional continual learning.  
    https://arxiv.org/abs/2609.22055

### 3.3 Foundational comparison methods

Also retain the established literature on:

- Experience replay with tiny episodic memories.
- Gradient Episodic Memory, GEM.
- Averaged Gradient Episodic Memory, A-GEM.
- Dark Experience Replay, DER and DER++.
- Elastic Weight Consolidation, EWC.
- Orthogonal Gradient Descent, OGD.
- Gradient Projection Memory, GPM.
- Task Affinity Groupings, TAG.
- Which Tasks Should Be Learned Together?
- Local Module Composition.
- MNTDP.
- PackNet.
- InfLoRA.
- LoDA.
- PLATE.
- Continual Learning through Control Minimization.
- To Retain or to Adapt? Generalizing Continual Learning.
- Stochastic Rising Bandits.
- Graph-Triggered Bandits.
- Fixed-share and multiplicative-weights algorithms.
- Relevant interference-aware expert-routing research.

In particular, investigate the closest prior art:

Interference-Aware Continual Vision–Language Learning via Instance-Level Expert Routing — ECCV 2026.

Its complete method has not been sufficiently compared in our previous investigations.

### 3.4 How to use the literature

Do not merely list related papers or transplant their architectures.

For every proposed mechanism, establish:

1. What scientific problem the original paper addresses.
2. What assumptions are necessary.
3. What information the algorithm uses.
4. Which component of GAUSE it could improve.
5. Whether those assumptions hold in our current setting.
6. What additional memory, parameters and computation it requires.
7. Whether the proposed GAUSE mechanism duplicates established research.

Distinguish full-text findings from abstract-only findings.

The literature review is sufficiently developed for initiating M3 experiments. Do not delay implementation indefinitely by expanding the reading list.

However, additional targeted novelty investigation will be necessary before implementing the more ambitious retention-responsibility mechanism.

---

# PART II — Adaptive Modular GAUSE architecture

## 4. Fundamental design principles

The new architecture should separate responsibilities that the original GAUSE competition mechanism attempted to address simultaneously.

### 4.1 Prediction responsibility

Determine which learner should make the current prediction.

This decision must be causal.

The system must not use the current target, current prediction error or other unavailable feedback when selecting the prediction provider.

### 4.2 Learning responsibility

Determine which learner receives the current learning opportunity after feedback becomes available.

The most competent learner is not necessarily the learner with the greatest future learning potential.

### 4.3 Retention responsibility

Determine which learner must preserve a previously acquired capability.

A learner need not necessarily preserve every capability it has ever acquired if the population reliably preserves that capability elsewhere.

### 4.4 Capacity responsibility

Determine which parameters, modules, memory slots and computational resources remain available for future learning.

Capacity must be measured explicitly rather than inferred entirely from affinity or activation statistics.

### 4.5 Core distinction

The following four decisions must not automatically be equivalent:

- Who predicts?
- Who learns?
- Who remembers?
- Which resources are reserved?

The architecture should allow these responsibilities to differ.

---

## 5. Conceptual system pipeline

The intended future architecture is:

```text
Non-stationary environment
          |
          v
Available task context and input
          |
          v
Causal prediction router
          |
          v
Fixed-capacity expert population
          |
          v
Prediction and observed feedback
          |
          v
M2: Learning allocation
          |
          v
M3: Knowledge-protected update
          |
          v
Update selected expert parameters
          |
          v
M4: Functional expert state
          |
          v
Retention-responsibility manager
          |
          v
M5: Adaptation and capacity management
          |
          +------ Feedback to future decisions
```

All components operate under explicit global parameter, memory, information and computation constraints.

This diagram describes a target research architecture, not a requirement to implement every component immediately.

---

## 6. Revised interpretation of M1–M6

Preserve the original mechanism-investigation framework where useful, but broaden its definitions explicitly.

| Mechanism | Revised responsibility |
|---|---|
| M1 — Method selection | Select among available learning strategies when such a choice exists. |
| M2 — Learning allocation | Decide who receives learning, incorporating compatibility and assignment stability. |
| M3 — Learning execution | Determine how learning is performed, including update allocation, replay, projection and knowledge protection. |
| M4 — Functional expert state | Maintain competence, uncertainty, dependency, trainability, utilization and possibly affinity. |
| M5 — Adaptation | Determine when assignments, protection obligations or available capacity should change. |
| M6 — Integration | Integrate justified mechanisms and validate their interactions. |

M3 is explicitly extended beyond the original question of winner-take-all versus shared updates.

Knowledge protection inside an individual learner is now a central M3 research question.

Prediction serving and resource management should be treated as cross-cutting architectural responsibilities.

Do not rename completed historical experiments retroactively.

---

## 7. Common mathematical research objective

Let the full learning-system state at time t be:

X_t = (expert parameters, optimizer states, prediction-routing state, learning assignments, historical memory, retention responsibilities, functional expert statistics, available resource budgets).

Let a_t be the action controlling learning allocation, protected parameter updates, responsibility transfers or capacity changes.

Let ξ_t denote incoming observations and environmental randomness.

The system evolves according to:

X_(t+1) = F(X_t, a_t, ξ_t).

The overarching optimization objective is to minimize expected cumulative causal prediction loss and relevant resource costs:

minimize over policy π:

E_π[ Σ_t (L_served,t + β C_t) ].

Subject to:

- Total stored parameters ≤ parameter budget.
- Trainable parameters ≤ trainable-capacity budget.
- Historical memory ≤ memory budget.
- Learning and assessment computation ≤ computation budget.
- Important retained capabilities satisfy explicitly defined protection criteria where feasible.

C_t may represent assessment, training, routing or reassignment costs.

This formulation should guide architectural decisions, but it is not yet a solved stochastic-control problem.

Do not claim that any one-step approximation guarantees optimal long-term learning.

Specialization is not itself the objective. It is a possible consequence of effective learning organization.

---

# PART III — Candidate research mechanisms

The following mechanisms define our longer-term research roadmap.

Do not implement all of them together.

## 8. Idea A: Knowledge-protected learning inside each expert

### Motivation

The quality-gated GAUSE experiment discovered the intended task grouping in 12/12 acquisition histories.

However, previously acquired knowledge was damaged when related tasks were subsequently learned.

This suggests that assigning a related task to an appropriate expert may be insufficient when its update remains unrestricted.

Instead of solving interference entirely through M2, investigate M3 mechanisms that directly modify the learning process.

### Candidate A1: Experience replay

For current-task loss L_current and historical-memory loss L_memory, use:

L_train = (1 − β) L_current + β L_memory.

The gradient is:

g_replay = (1 − β) g_current + β g_memory.

This introduces continued practice of important previous tasks.

### Candidate A2: A-GEM-style protection

Let:

- g = gradient on the current task.
- m = gradient on eligible remembered tasks.

If the gradients conflict, project the current gradient onto the boundary of the memory-compatible half-space:

g_protected = g − [(gᵀm)/(mᵀm)]m.

Apply this projection only when gᵀm < 0 and the memory gradient is nonzero.

Otherwise retain g.

The projection satisfies, up to numerical tolerance:

mᵀg_protected ≥ 0.

For a sufficiently small step, this prevents an increase in aggregate memory loss to first order.

It does not guarantee that:

- Every historical task improves.
- Finite-step historical loss never increases.
- The population retains all capabilities.
- The method remains effective under drift.
- Long-term performance improves.

These limitations must be measured rather than hidden.

### Candidate A3: Individual-task gradient constraints

A later extension may use separate task gradients and solve:

minimize over v:

0.5 ||v − g||²

subject to:

m_sᵀv ≥ 0 for every designated protected task s.

This resembles GEM.

Do not introduce this additional optimization in the first experiment unless necessary for an explicitly justified comparison.

### Candidate A4: Parameter isolation

Investigate task-specific unit or parameter masks after establishing replay and projection baselines.

Inspired by HAT, PackNet, GRAPA and modular continual learning.

Protected parameters can potentially remain reusable without remaining freely modifiable.

---

## 9. Idea B: Stable and protection-aware learning allocation

### Motivation

Our previous allocators frequently reconsidered learning recipients every round.

The interference-aware allocator exhibited much more switching than adaptive matching.

However, we have not experimentally established whether switching caused the performance gap.

### Candidate B1: Persistent ownership

Maintain an explicit learning-owner map:

o(r) = expert currently responsible for learning task r.

Reassess ownership only when accumulated evidence justifies a change.

Potential mechanisms include:

- Periodic reassessment.
- Hysteresis.
- Evidence accumulation.
- Assignment freezing after discovery.
- Drift-triggered reconsideration.

Do not assume that completely frozen ownership is universally optimal.

### Candidate B2: Protected learning potential

For expert i and incoming task r, estimate the gradient that would actually be permitted by its protection mechanism.

Let:

g_(i,r) = ordinary current-task gradient.

v_(i,r) = protected update direction.

A first-order estimate of useful current-task learning is:

G_protected(i,r) ≈ h g_(i,r)ᵀ v_(i,r).

Here h is the learning rate.

For an exact Euclidean projection onto a feasible cone containing the origin, the relationship between gradient alignment and retained gradient energy can be characterized mathematically.

We should derive these properties rather than treating the projected-gradient norm as a universal trainability guarantee.

### Candidate B3: Sustained trainability

Investigate whether short sequences of updates reveal information unavailable from one-step previews.

Possible inspiration:

- CP-MoE transient experts.
- Optimization Readiness.
- Rising-bandit learning investment.
- Functional task-affinity estimation.

However, any temporary expert, candidate update or warm-up training must count against explicit resource budgets.

Do not implement another expensive per-round preview mechanism merely because the previous one failed.

### Candidate B4: Unbalanced assignment

The current matching baseline benefits from a balanced two-task-per-learner prior.

Later, investigate matching that permits unequal task ownership and explicitly accounts for capacity or workload.

Compare against strong unbalanced and cost-aware assignment baselines before claiming an advantage.

---

## 10. Idea C: Transferable retention responsibility

This is a primary candidate for a potentially distinctive population-level contribution.

### Motivation

A population may unnecessarily restrict its ability to learn if every expert is required to preserve every capability it has ever acquired.

Suppose expert 1 is the only expert capable of performing task A adequately.

Expert 1 should protect A.

If expert 2 subsequently acquires A to an acceptable standard, the population could potentially transfer the responsibility for retaining A to expert 2.

Expert 1 would then have more freedom to acquire other capabilities.

### Mathematical formulation

Let:

L_(i,s) = estimated loss of expert i on capability s.

ε_s = acceptable loss threshold for capability s.

z_(i,s) ∈ {0,1} = whether expert i carries retention responsibility for capability s.

A conceptual coverage constraint is:

Σ_i z_(i,s) ≥ 1

for every capability designated for retention.

A responsibility assignment should imply:

z_(i,s) = 1 ⇒ L_(i,s) ≤ ε_s.

Equivalently, the population should preserve at least one sufficiently capable expert for each important retained task.

This capability constraint alone does not guarantee successful retrieval by the causal prediction server.

### Capability dependency

A preliminary statistic is:

R_(i,s) = max(0, min_(j≠i) L_(j,s) − L_(i,s)).

This estimates how much worse the best alternative expert is compared with expert i.

Large dependency may justify stronger protection.

However:

- Estimated losses can be noisy.
- Historical samples may be stale.
- Redundancy may be temporary.
- The router may not retrieve the alternative expert.
- Two apparently redundant experts can fail together.
- Future task demand may change.

### Proposed responsibility-transfer protocol

A future handover mechanism should investigate the following sequence:

1. Identify a candidate redundant capability.
2. Assess the proposed receiving expert on causally available validation memory.
3. Require an appropriate confidence or safety margin.
4. Verify that prediction serving can retrieve the proposed replacement.
5. Provisionally assign the receiving expert's protection obligation.
6. Maintain the incumbent's protection until the replacement is verified.
7. Transfer responsibility as a coordinated state change.
8. Monitor subsequent capability and serving performance.
9. Revoke or roll back the transfer if the replacement fails the retention criterion.

No protected capability should be released merely because two point estimates appear similar.

An evaluator-only probe must never become the handover decision mechanism.

Any capability copying, distillation or additional training required to establish redundancy must count toward learning resources.

### Potential research contribution

The question is not merely whether knowledge protection works.

It is whether reallocating protection obligations across a bounded population increases available plasticity while preserving population-level capability and retrieval.

Possible mathematical directions include:

- Constrained assignment.
- Dynamic capability coverage.
- Redundancy-aware optimization.
- Uncertainty-aware responsibility transfer.
- Minimum-cost protection.
- Sequential allocation under partial information.
- Safety margins for capability preservation.

The broad idea has substantial prior art in modular continual learning and expert stabilization. Do not claim novelty until the closest competing approaches have been examined.

### Future comparison methods

When this stage becomes appropriate, compare:

- Uniform protection of every observed task.
- Fixed task ownership with protection.
- Individual expert-specific historical protection.
- Static population-level responsibility assignment.
- Dynamic responsibility transfer.
- Protected adaptive matching.
- Protected capacity-matched monolith.

This mechanism is not authorized for immediate implementation.

---

## 11. Idea D: Functional expert state instead of winner reinforcement

### Motivation

The original GAUSE affinity vector is normalized across tasks.

This creates competition between task affinities even when multiple tasks are compatible.

A learner capable of solving A and B should not necessarily be forced to reduce its affinity for one merely because it improves on the other.

### Candidate expert state

Investigate separate state variables:

1. Competence:

C_(i,r) = estimated performance of expert i on task r.

2. Capability dependency:

R_(i,r) = estimated population reliance on expert i for task r.

3. Uncertainty:

V_(i,r) = uncertainty or staleness of the competence estimate.

4. Trainability:

T_(i,r) = expected ability to improve on task r.

5. Protected learning potential:

P_(i,r) = estimated useful learning remaining after protection.

6. Capacity utilization:

K_i = measured resource occupation, reservation or availability.

7. Training and serving history:

Counts, recency, assignment history and actual usage.

These quantities need not share the same normalization.

Competence estimates for related tasks can simultaneously be high.

### Protected gradient diagnostic

For g ≠ 0, define:

P_energy = ||g_protected||² / ||g||².

For exact orthogonal projection, this quantity lies between zero and one.

It measures how much gradient energy remains available after protection.

It does not alone measure:

- Absolute progress.
- Gradient reliability.
- Long-horizon learning value.
- Future specialization.

Initially use it as a diagnostic rather than a decision rule.

### Optimization Readiness

Inspired by the Predicting Plasticity paper, investigate the relationship between:

- Gradient strength.
- Minibatch gradient variance.
- Gradient reliability.
- Actual learning improvement.

Do not automatically transfer ordinary-SGD theoretical guarantees to projected or replay-based optimization.

### Affinity regularization

Preserve the original affinity mechanism as a candidate for later M4 investigation.

A fixed-share EG update could take the form:

α_new = (1 − ρ) α_EG + ρ/R.

This prevents complete affinity concentration and supplies a positive lower bound.

However, regularized affinity may also change assignment stability.

Its usefulness remains unestablished.

A later M2 × M4 experiment should isolate score design from affinity-update dynamics.

Do not prioritize another affinity sweep before completing the initial M3 investigation.

---

## 12. Idea E: Geometry-aware and capacity-aware knowledge protection

### Geometry-aware protection

Historical feature covariance or gradient subspaces may help protect important directions.

A candidate covariance-damped update is:

ΔW = −hG(I + κC)^(-1).

Here:

- G is the current gradient.
- C is a positive semidefinite historical feature statistic.
- κ determines the protection strength.

This is mathematically interpretable as a locally regularized update.

However, our current benchmark uses the same isotropic Gaussian distribution for the eight continuous input features across all tasks.

Consequently, first-layer raw-input covariance does not provide useful task-specific directional information in expectation.

The task-label columns differ, but the continuous-feature covariance is approximately identity.

Therefore, first-layer input-covariance protection may act principally as uniform learning-rate reduction rather than selective protection.

Do not implement this as our first M3 method.

Later, investigate:

- Hidden-layer representation geometry.
- Task-specific gradient subspaces.
- Output Jacobians.
- Functional sensitivity.
- Dependency-weighted protection.

### Capacity ledger

Inspired by HAT, GRAPA, MoRAM and related modular architectures, investigate whether task specialization can be associated with actual reserved parameter resources.

A possible state is a task-by-unit or task-by-parameter mask.

Distinguish:

- A parameter being frequently activated.
- A parameter contributing to a particular task.
- A parameter being physically reserved or protected.
- A parameter remaining available for future updates.

Activation utility alone must not be described as physically committed capacity.

A meaningful capacity ledger should measure actual masks, stored parameters, trainable resources or memory reservations.

---

## 13. Idea F: Adaptation, renewal and finite modular reuse

### M5 adaptation

Distinguish among:

- A temporarily dormant task.
- A task whose target relationship has changed.
- An obsolete capability.
- A previously unseen task.
- A learner that has lost plasticity.
- A prediction-routing failure.

These situations require different responses.

A sudden increase in current loss does not automatically justify resetting an expert or permanently releasing previous knowledge.

### Drift response

Investigate causal feedback-based drift detection.

The current changed-A benchmark preserves the input distribution and task label while changing the target function.

An input-only novelty detector cannot reliably identify this type of concept drift.

Therefore, investigate observed prediction residuals, persistent degradation, uncertainty and other causally available evidence.

### Plasticity renewal

Inspired by continual backpropagation, ReDo and UPGD, investigate renewal only if plasticity loss is actually established.

Potential diagnostics:

- Learning improvement on new tasks under equal update budgets.
- Gradient strength and reliability.
- Activation saturation.
- Effective rank, with appropriate limitations.
- Fraction of low-utility units.
- Comparison with freshly initialized learners.

Do not equate rarely used units on the current task with dispensable units across the population.

### Finite compositional architecture

A longer-term architecture may contain:

f_r(x) = f_shared(x) + Σ_j a_(r,j) f_j(x).

Here:

- f_shared represents reusable shared knowledge.
- f_j represents a specialist module.
- a_(r,j) determines task-dependent module activation.

Potential modules include:

- Independent experts.
- Shared feature extractors.
- Protected adapters.
- Rank-one associative memory components.
- Reusable residual modules.

The total stored capacity must remain explicitly constrained.

Unlike expanding expert systems, we cannot assume that new tasks automatically justify adding parameters.

Future mechanisms may need to decide whether to reuse, protect, modify, merge, reclaim or recycle modules.

These architectural changes remain conditional on the evidence from simpler experiments.

---

# PART IV — Immediate implementation authorization

## 14. Stage 2: M3 knowledge-protection investigation

This is the immediate implementation priority.

The previous research concentrated extensively on allocation while retaining ordinary SGD.

We now need to determine whether knowledge protection changes the usefulness of different allocation mechanisms.

### Primary scientific questions

1. Does knowledge protection improve continual learning under the current benchmark?
2. Does quality-gated GAUSE retain its acquisition advantage once learning is protected?
3. Does competitive allocation provide value beyond matching when both receive the same protection?
4. Does a population offer value beyond an equally protected monolithic network?
5. Does protection introduce a new plasticity or adaptation bottleneck?
6. How do allocation and update mechanisms interact?

The first experiment must not implement dynamic retention transfer, a new router, a new affinity update or a modular expansion architecture.

We need to isolate the effect of knowledge protection.

---

## 15. Experimental factorial design

Use the following four systems:

### System A — Original V4-derived GAUSE

Use the exact preserved neural-study implementation of its competition score:

S_i = q_i + λ α_(i,r) − λ(max_s α_(i,s) − α_(i,r)).

Retain the original quality-weighted EG rule and inherited hyperparameters.

### System B — Quality-gated GAUSE

Use the previously implemented quality gate:

E = {i : q_i ≥ max_j q_j − δ}.

Select the highest original GAUSE score among eligible experts.

Retain δ = 0.05 and the previously locked settings unless a verified implementation discrepancy requires correction.

### System C — Adaptive balanced matching

Use the existing matching implementation:

- Balanced ownership map.
- Causal smoothed loss estimates.
- Existing switching cost.
- Existing tie semantics.

Do not weaken matching or remove its stability mechanism.

### System D — Capacity-matched monolith

Use a genuinely shared neural network with the same total trainable parameter budget as the population.

Do not construct a bank of independently indexed task-specific models and call it a monolith.

All tasks must use the shared model parameters.

### Three update mechanisms

For each system, compare:

1. Ordinary SGD.
2. Experience replay.
3. A-GEM-style gradient projection.

The complete matrix is:

| System | SGD | Replay | A-GEM |
|---|---|---|---|
| Original GAUSE | Yes | Yes | Yes |
| Quality-gated GAUSE | Yes | Yes | Yes |
| Adaptive matching | Yes | Yes | Yes |
| Capacity-matched monolith | Yes | Yes | Yes |

This yields 12 experimental configurations.

Use:

- Six fresh independent reporting environments.
- Two initialization seeds.
- Two return conditions.
- Twelve configurations.

Total:

6 × 2 × 2 × 12 = 288 reporting trajectories.

Do not automatically include additional gain-minus-damage, privileged allocation, EWC, HAT or DER arms.

Their implementations and results remain available for future targeted investigations.

---

## 16. Preserve the established benchmark

Initially retain the existing controlled neural benchmark.

The previous setting uses:

- Four labeled tasks: A, B, C and D.
- Two hidden task families.
- Eight continuous input features.
- Four task-label features.
- Two homogeneous width-16 tanh learners.
- Total population parameter count of 448.
- A capacity-matched width-32 monolith with 448 parameters.
- The existing nonlinear target generator.
- The existing observation-noise distribution.
- The inherited batch sizes and learning rate.
- The existing gradient-clipping convention.

Verify these details against the repository rather than reimplementing them from memory.

The task schedule is:

A → B → C → D → A → B → C → D → A.

Retain 100 updates per block, giving 900 committed updates per trajectory.

Use two return conditions:

1. A remains unchanged.
2. A changes at its first return, following the existing projection-drift construction.

Other tasks remain unchanged.

Do not provide the allocator, protection mechanism or prediction server with hidden family identities or advance drift indicators.

### Environment selection

Use already inspected environments for debugging and development.

Select fresh reporting environments with the established metadata-only procedure that balances the three unlabeled task-pairing patterns:

- AB / CD.
- AC / BD.
- AD / BC.

Select two environments per pairing.

Choose and document a new seed range after verifying that it does not overlap with previous development or reporting seeds.

Publish the complete selection procedure and inspected-seed log.

No model performance may influence environment acceptance.

Lock all reporting seeds before running the primary experiment.

---

## 17. Model initialization and shared acquisition

For the three population systems, reuse the controlled shared-A acquisition strategy from the quality-gate and interference-allocation studies.

Train persistent learner identity 0 on A for the initial 100 updates.

Because no inactive historical task exists during this first block, replay and A-GEM should reduce to the ordinary current-task update.

Verify that this actually holds.

After A acquisition, copy the complete compatible state into the population arms:

- Model parameters.
- Optimizer state.
- Affinity state where applicable.
- Causal serving estimates.
- Historical memory.
- Training-recipient history.
- Relevant counters.
- Random tapes.
- Data-stream state.

For matching, initialize the same causally justified ownership map used in the previous controlled-prefix design.

Do not use hidden task-family information.

The monolith cannot share the population's exact parameter trajectory.

It should instead receive:

- The same observations.
- The same initialization-seed convention appropriate to its architecture.
- The same initial 100 learning opportunities.
- The same historical-memory construction.
- Its own independently appropriate parameter state.

Verify exact common-prefix identity within compatible population arms and within the monolith's update-rule arms.

Explicitly state that the primary comparisons are conditional on controlled initial A acquisition.

Do not describe the population comparison as an unrestricted end-to-end discovery study.

---

## 18. Common historical memory and causal protection-set definition

This is an important implementation requirement.

Different allocators must not receive arbitrarily different protection obligations chosen to favor their respective outcomes.

### 18.1 Historical training memory

Use a shared FIFO training-memory buffer containing up to 32 previously observed training examples per task.

Across four tasks, this provides a maximum of 128 stored examples.

The initial proposal is to populate this memory using previously observed gradient-training examples.

Keep the separate current-task quality-assessment batch outside the replay-training buffer.

This prevents the same independent quality-assessment examples from silently becoming replay-training data.

All systems receive the same permitted observations and memory allowance.

The SGD baseline may maintain identical bookkeeping for experimental consistency, but it must not use the historical examples for gradient updates.

Report both actual used memory and permitted memory.

### 18.2 Common protection-set rule

For this initial experiment, use a simple, common causal historical protection rule rather than introducing dynamic retention responsibility.

One proposed rule is:

For each previously observed task, maintain the dominant actual training recipient during its most recently completed visit.

Compute dominance from a predefined recent history window, such as the final 50 observed updates of that visit.

Break ties using the most recent tied recipient.

Update this historical protection map only after a task transition is observed.

It must not depend on future block boundaries, hidden family labels, offline evaluation losses or the method's reporting outcomes.

For a selected expert i on current task r, protect:

P_i(t) = previously observed inactive tasks for which i is the recorded historical protection recipient.

For the monolith, the same rule assigns every previously observed task to the only learner.

Importantly:

- This protection map is distinct from the prediction server.
- It is distinct from matching's declared ownership map.
- It is not yet a verified capability-responsibility mechanism.
- It is a common causal proxy used to establish an interpretable first comparison.

All population allocators must use the same rule.

Different histories may produce different protection sets, which is an expected consequence of different allocation trajectories.

Please independently examine whether this definition introduces a serious methodological problem.

If an alternative definition is scientifically preferable, explain and lock it before reporting.

Do not change protection-set definitions after observing performance.

### 18.3 Sampling historical examples

For the selected learner:

- Exclude the currently active task from the historical protection set.
- Sample up to 16 historical examples per protected update.
- Use a predefined task-balanced sampling procedure across eligible inactive tasks.
- Use deterministic seeded random tapes.
- Document handling of underfilled buffers.
- Use the same sampling procedure for replay and A-GEM.
- Use equivalent historical examples when comparing identical states and protection sets.

If no eligible historical examples exist, both protected methods reduce to the ordinary current-task update.

### 18.4 Memory timing

Insert current training examples into the FIFO only after their learning decision has been made and the update committed.

Do not permit future observations to enter the historical buffer.

Use stored labels as they were observed.

### 18.5 Changed-task handling

The currently active task is excluded from historical protection.

Thus, when A changes, obsolete A labels are not automatically used to oppose learning the new A target.

The FIFO for A refreshes causally as new observations arrive.

Do not reset old memory based on an evaluator-only drift flag.

Do not introduce a new drift detector in Stage 2.

Measure and document the limitations of FIFO memory under changing target relationships.

---

## 19. Detailed update-rule implementation

Implement the update mechanisms in a common interface so that the allocation mechanism remains independent of the choice of gradient protection.

A possible software abstraction is:

```python
class UpdateRule:
    def propose_update(
        self,
        parameters,
        current_batch,
        historical_batch,
        optimizer_state,
        configuration,
    ):
        ...

    def diagnostics(self):
        ...
```

The exact interface should follow the repository's existing conventions.

### 19.1 Standard SGD

Compute:

g = ∇ L_current.

Apply the inherited clipping rule and commit:

θ_new = θ_old − h g_clipped.

Verify equivalence with the previous standard-SGD implementation under compatible conditions.

### 19.2 Experience replay

Compute:

g_current = ∇ L_current.

g_memory = ∇ L_memory.

Use a fixed equal-weight replay mixture:

g_replay = 0.5 g_current + 0.5 g_memory.

When there is no eligible memory:

g_replay = g_current.

Apply the inherited clipping convention to the final update direction.

Commit one combined parameter update.

Do not perform one current update followed by a second replay update.

The 0.5 coefficient is a predefined experimental setting, not a claimed optimal value.

Do not tune it using reporting environments.

Document that replay changes both historical supervision and the effective weighting of the current gradient.

If a learning-rate or gradient-scale sensitivity study is needed later, propose it separately.

### 19.3 A-GEM-style projection

Compute the current gradient g and aggregate memory gradient m.

If gᵀm < 0 and m is nonzero:

v = g − [(gᵀm)/(mᵀm)]m.

Otherwise:

v = g.

Apply gradient clipping to the final direction.

Commit:

θ_new = θ_old − hv.

Establish numerically stable handling of zero and nearly zero memory gradients.

Record any special numerical branch.

Verify projection properties on deterministic examples and floating-point tolerance cases.

Do not silently introduce an epsilon denominator that materially violates the intended constraint.

### 19.4 Original affinity updates

For original and quality-gated GAUSE, preserve the existing affinity-update rule.

Continue using the previously defined independent post-update quality measurement.

Because M3 changes the selected expert's actual update, the resulting quality and future affinity trajectory may change.

That interaction is part of the experimental treatment.

Do not simultaneously modify the EG equation or its hyperparameters.

### 19.5 Prediction-serving state

Retain the existing causal EMA-based prediction-serving policy for all population systems.

Do not replace it with an ownership map, a best-expert oracle, a new learned router or an ensemble.

The monolith serves its own prediction.

Prediction error must be scored before the current target becomes available for training allocation.

---

## 20. Suggested causal execution loop

The intended per-round sequence is:

```python
for t in range(total_rounds):

    # 1. Observe available input and task context.
    context, x = stream.observe_input(t)

    # 2. Choose prediction provider using past information.
    server = prediction_router.select(context, state)

    # 3. Produce the causal prediction.
    prediction = predict(server, x)

    # 4. Observe current target and score the prediction.
    y = stream.observe_target(t)
    served_loss = loss(prediction, y)

    # 5. Assess current learner competence.
    current_losses = assess_current_learners(x, y)

    # 6. Select the training recipient.
    recipient = allocator.select(
        current_losses,
        affinity_state,
        past_assignment_state,
    )

    # 7. Determine historical protection obligations.
    protected_tasks = historical_protection_set(
        recipient,
        active_task=context.task,
        history=state.history,
    )

    # 8. Sample causally available historical training examples.
    historical_batch = sample_memory(
        protected_tasks,
        state.memory,
    )

    # 9. Compute the selected update.
    direction = update_rule.compute(
        current_batch=(x, y),
        historical_batch=historical_batch,
    )

    # 10. Commit exactly one actual learner update.
    apply_update(recipient, direction)

    # 11. Obtain the independent quality assessment.
    update_quality = assess_updated_recipient()

    # 12. Advance the inherited affinity and serving statistics.
    update_algorithm_state(
        current_losses,
        update_quality,
        recipient,
    )

    # 13. Update training history and historical memory.
    update_history_and_memory()

    # 14. Record evaluator-only diagnostics.
    observer.record()
```

This is conceptual pseudocode.

Adapt it to the exact repository's observation, scoring, quality and EMA timing.

Do not inadvertently make the proposed sequence differ from the previous causal contract.

In particular, ensure the current pre-update feedback available to training allocation remains separate from the information available to prediction serving.

---

# PART V — Experimental rigor

## 21. Resource fairness

We must distinguish several types of experimental fairness.

### 21.1 Parameter capacity

All main systems should have the same 448 trainable model parameters.

Count all additional:

- Router parameters.
- Task-specific masks.
- Stored model copies.
- Optimizer states.
- Auxiliary trainable parameters.

The first M3 study should not introduce additional learned architectural parameters.

### 21.2 Learning opportunities

Retain:

- 900 committed updates per conceptual trajectory.
- 16 current training examples per round.
- The inherited separate assessment minibatch.

Only one actual update is committed per round.

### 21.3 Historical examples

Replay and A-GEM should use the same historical-example allowance.

Neither should receive privileged historical observations unavailable to the other.

### 21.4 Gradient computation

Ordinary SGD, replay and A-GEM do not have equal computational requirements.

Record:

- Current-task gradient evaluations.
- Historical-gradient evaluations.
- Number of examples contributing to gradients.
- Forward passes.
- Backward passes.
- Temporary arrays.
- Memory reads.
- Persistent numeric state.
- Candidate update calculations.
- CPU time.
- Wall-clock time.
- Peak process memory.

Replay and A-GEM should use equivalent current and historical data allowances, even if their implementations have different arithmetic costs.

### 21.5 Matched-computation qualification

The primary study matches actual learning opportunities, parameters and permitted historical memory.

It does not necessarily match total native computation.

Therefore, do not claim computational superiority or equal FLOP budgets from this design alone.

If protected methods show promising results, propose a subsequent matched-computation sensitivity study before making efficiency claims.

### 21.6 Observer costs

Evaluation-only diagnostic computation must remain separate from algorithmic computation.

Record its resource costs separately.

No method may use evaluator-only observations when selecting recipients or modifying updates.

---

## 22. Primary evaluation metrics

Preserve the earlier online evaluation framework.

### 22.1 Prediction performance

Use mean causal pre-update prediction MSE over rounds 100–899 as the primary endpoint.

Also report:

- Full 900-round cumulative prediction loss.
- Initial B/C/D acquisition loss.
- Post-acquisition return loss.
- Unchanged-return loss.
- Changed-A adaptation loss.
- Per-task and per-environment results.
- Final macro-average capability.

### 22.2 Knowledge retention

Retain the established protected endpoints:

1. Original A loss immediately after learning B.
2. Zero-shot loss when unchanged tasks return.
3. Dormant B/C/D loss after the first returning-A block.

For each endpoint, report:

- Actual served loss.
- Best available population capability.

This gives six protected measurements.

Do not interpret the new target's initial error after concept drift as forgetting of the original target.

Retain original-A and changed-A evaluation probes separately.

### 22.3 Adaptation and recovery

Record the existing recovery checkpoints:

0, 1, 5, 20, 50 and 100 updates.

Measure:

- Recovery speed.
- Cumulative adaptation loss.
- Final adapted performance.
- Damage to dormant capabilities during adaptation.

### 22.4 Task grouping

Retain functional grouping measurements after acquisition and at final evaluation.

Use hidden family identities only for offline evaluation.

Correct family grouping is a diagnostic, not sufficient evidence of successful continual learning.

### 22.5 Population capability and serving decomposition

For task s:

C_s = min_i L_(i,s).

Compute each learner's task-average loss before taking the minimum.

The offline serving gap is:

H_s = L_served,s − C_s.

Report both quantities.

A capable expert being unavailable to the causal router is a different failure from the population actually losing that capability.

The offline best-learner minimum must never become the deployed serving rule.

---

## 23. New M3 diagnostic measurements

Add the following diagnostic measurements where computationally feasible.

### 23.1 Gradient conflict

Measure:

g_currentᵀg_memory.

Also report normalized gradient cosine similarity when both gradients are nonzero.

Separate:

- Conflicting updates.
- Positively aligned updates.
- Near-zero historical gradients.

### 23.2 Protection activation frequency

Measure how frequently A-GEM modifies the original gradient.

Separate:

- New-task acquisition.
- Unchanged returns.
- Changed-task adaptation.

### 23.3 Gradient energy retained

For A-GEM, record:

||g_protected||² / ||g_current||².

Handle zero-gradient cases explicitly.

Distinguish the pre-clipping projection diagnostic from the final clipped update.

### 23.4 Current-task learning sacrifice

Measure whether knowledge protection reduces progress on the current task.

Compare:

- Before-update current-task loss.
- After-update current-task loss.
- Actual committed improvement.
- Protection-adjusted gradient alignment.

Where appropriate, use a temporary unrestricted-update comparison on predefined diagnostic states.

Do not perform a second committed update.

### 23.5 Actual historical interference

Using independent evaluator-only assessment samples, measure changes in inactive-task losses caused by committed updates.

Separate:

- Positive transfer.
- Destructive interference.
- Individual learner capability.
- Population capability.
- Actual served performance.

### 23.6 Population redundancy

At frozen evaluation checkpoints, measure how many experts can adequately perform each observed task.

If using a capability threshold, define it independently and before reporting.

Include continuous competence gaps so conclusions do not depend entirely on an arbitrary threshold.

This is preliminary evidence for the later retention-responsibility mechanism.

Do not implement responsibility transfer yet.

### 23.7 Recipient switching

Record:

- Within-block training-recipient switches.
- Changes between visits to the same task.
- Matching-map changes.
- Prediction-serving changes.
- Historical protection-map changes.

Keep these concepts separate.

### 23.8 Trainability and plasticity

Collect inexpensive trainability diagnostics where appropriate.

A simple current-gradient norm is not sufficient evidence of plasticity.

If estimating Optimization Readiness requires additional independent gradients, define a bounded diagnostic sampling schedule before execution.

Do not make it a new allocation signal.

---

## 24. Independent assessment data

Maintain a strict separation among:

1. Current training data.
2. Historical replay-training memory.
3. Current allocation or quality-assessment data.
4. Evaluator-only diagnostic samples.
5. Final evaluation probes.

The original task generator provides the means to construct independent assessment datasets.

Do not expose generator metadata, task-family structure, future observations or evaluator-only target functions to the actual learning mechanism.

Historical training memory must contain only causally observed examples.

---

# PART VI — Statistical analysis and decision criteria

## 25. Independent experimental units

The main independent uncertainty unit is the environment.

There are six independent reporting environments.

Two initializations, duplicated return conditions, repeated rounds and individual examples do not transform the experiment into 288 independent environmental replications.

Average the two initialization outcomes within each environment before computing the primary paired effects.

Report all six environment-level effects.

Use paired statistical comparisons.

Retain the three grouping strata and report grouping-level results.

The small sample size must be acknowledged.

---

## 26. Main factorial contrasts

For each allocation system, compare:

- Replay versus SGD.
- A-GEM versus SGD.
- A-GEM versus replay.

For each update mechanism, compare:

- Original GAUSE versus matching.
- Quality-gated GAUSE versus matching.
- Original GAUSE versus monolith.
- Quality-gated GAUSE versus monolith.
- Matching versus monolith.

Predefine the most consequential contrasts before reporting.

The factorial structure should also estimate whether protection interacts with allocation.

For example, let:

L_G,P = GAUSE loss with protection.

L_G,S = GAUSE loss with ordinary SGD.

L_M,P = matching loss with protection.

L_M,S = matching loss with ordinary SGD.

The interaction contrast is:

I = (L_G,P − L_G,S) − (L_M,P − L_M,S).

A negative interaction indicates that protection reduces GAUSE's loss more than it reduces matching's loss in absolute terms.

However, this does not by itself establish that protected GAUSE outperforms protected matching.

Report both interaction effects and absolute final performance.

Do not perform post-hoc selection among all 12 configurations and present the best observed configuration as a confirmatory result.

---

## 27. Predefined practical criteria

Retain the established practical-benefit framework:

- At least 10% mean paired prediction-error improvement for a strong benefit claim.
- Paired environment-level uncertainty intervals.
- Improvement in at least four of six environments.
- Consistency across the three task-grouping strata.
- Protection guards across the relevant historical-capability endpoints.

Use the previous retention tolerance:

Maximum allowed deterioration per environment and protected endpoint:

max(0.01 absolute MSE, 10% of comparator loss).

For relative prediction comparisons, compute the relative difference within each environment before averaging.

Do not substitute the ratio of grand means for the mean of paired relative effects.

Define the exact comparison family, interval procedure and treatment of multiple comparisons in the locked protocol.

The experiment remains a screening investigation rather than a fully powered confirmatory study.

### Retention-led improvement

A protection mechanism might substantially improve retention while producing similar prediction performance.

This may be scientifically meaningful even if it does not satisfy the 10% prediction-improvement threshold.

If desired, predefine a separate retention-led criterion before reporting, using:

- Meaningful retention improvement.
- Prediction noninferiority within a predefined margin.
- Environment-level consistency.
- Explicit computational costs.

Do not retrospectively introduce this criterion to rescue a failed candidate.

### Inconclusive results

A wide confidence interval is not evidence of equivalence.

Failure to demonstrate superiority is not proof of inferiority.

Do not treat lack of statistical significance as justification for declaring two mechanisms interchangeable.

---

## 28. Interpretation of possible outcomes

### Outcome A: Protected GAUSE beats protected matching and monolith

This would provide a meaningful reason to continue investigating population organization and competitive allocation.

Next:

- Investigate which protection mechanism enables the benefit.
- Analyze task grouping and retention.
- Investigate M2 assignment stability.
- Investigate relevant M2–M3 interactions.

Do not immediately claim a novel algorithm or release GAUSE v5.

### Outcome B: Quality-gated GAUSE benefits from protection but still loses to matching

This would support the hypothesis that unrestricted learning contributed to its previous failures.

However, competition would still lack evidence of additional value.

Next:

- Investigate stable and protection-aware learning ownership.
- Retain matching as the strongest reference.
- Determine whether population-specific mechanisms offer additional benefits.

### Outcome C: Protected matching remains strongest

Use matching as the working allocation foundation for subsequent research.

Do not preserve affinity-based competition merely to retain the GAUSE name.

Investigate whether dynamic retention responsibility creates benefits beyond protected matching.

### Outcome D: Protected monolith performs best

A fixed population may not be necessary for this benchmark.

Distinguish evidence of monolithic superiority from inconclusive differences.

Investigate whether the current benchmark has sufficient capacity pressure or modular structure to motivate a population.

Do not change the benchmark solely to create favorable GAUSE results.

Any new environment must correspond to an independently justified scientific problem.

### Outcome E: Replay beats A-GEM

Prefer the simpler established protection mechanism unless another scientific requirement justifies projection.

For example, projection may have potential under stricter replay or memory constraints, but that requires separate evidence.

### Outcome F: A-GEM preserves knowledge but damages adaptation

Investigate the stability–plasticity trade-off.

Determine whether protection removes too much useful gradient information.

This may motivate:

- Responsibility-aware protection.
- Softer constraints.
- Selective protection sets.
- Functional gradient geometry.

### Outcome G: All protected methods fail

Analyze:

- Memory quality.
- Replay sampling.
- Obsolete labels.
- Insufficient capacity.
- Conflicting protection constraints.
- Learning-rate effects.
- Assignment stability.

Do not automatically proceed to a more complex architecture.

Formulate a specific unresolved hypothesis first.

---

# PART VII — Software organization, testing and reproducibility

## 29. Proposed research directory

Use an isolated structure such as:

```text
research/adaptive_modular_gause/
    README.md
    ARCHITECTURE.md
    LITERATURE.md
    ROADMAP.md
    PROTOCOL.md
    MATHEMATICS.md

    core/
        allocation.py
        update_rules.py
        memory.py
        protection_sets.py
        serving.py
        diagnostics.py
        resources.py

    experiments/
        stage2_protection.py
        preflight.py
        reporting.py
        analyze.py
        verify.py

    configs/
        development.json
        reporting.json
        source_lock.json
        protocol_lock.json

    tests/
        test_update_rules.py
        test_memory.py
        test_protection_sets.py
        test_causal_serving.py
        test_resources.py
        test_reproducibility.py

    results/
        preflight/
        reporting/
        verification/

    figures/
    REPORT.md
    DELIVERY_MANIFEST.json
```

This is a suggested organization.

Reuse established repository components rather than duplicating them unnecessarily.

Adjust file names if the existing codebase has better conventions.

Do not edit historical research files to force compatibility.

---

## 30. Required verification tests

Before reporting, verify at least the following.

### Baseline correctness

- Standard SGD reproduces the inherited update under compatible settings.
- Original GAUSE allocation remains unchanged.
- The quality gate matches the existing implementation.
- Adaptive matching preserves its previous objective and tie rules.
- Monolith parameters are genuinely shared.
- Total trainable parameter counts are correct.

### Replay correctness

- Only eligible historical examples are selected.
- Historical data are causally observed.
- Current-task and memory losses receive the predefined weighting.
- Replay commits exactly one parameter update.
- Empty memory reduces to ordinary SGD.
- Historical sampling is reproducible.

### A-GEM correctness

- Conflicting gradients are projected correctly.
- Nonconflicting gradients remain unchanged.
- Zero and near-zero memory gradients are handled safely.
- The final projected direction satisfies the intended constraint within numerical tolerance.
- Clipping does not invalidate the directional constraint.
- No additional actual parameter update occurs.

### Protection-set correctness

- The same causal rule is used across population allocation methods.
- Current tasks are excluded from historical protection.
- Historical recipient estimates use only observed assignments.
- No hidden family identity is used.
- No future transition is used.
- The monolith follows the same general protection-set rule.
- Drift does not trigger privileged historical-memory resets.

### Causal serving correctness

- Current targets do not influence prediction selection.
- Served losses are scored before learning.
- Training allocation receives only permitted current feedback.
- Evaluator-only samples never enter allocation or training.
- Diagnostic execution cannot alter training outcomes.

### Reproducibility

- Seed-zero behavior.
- Deterministic seeded replay sampling.
- Learner-label permutation invariance where applicable.
- Stable tie resolution.
- Exact checkpoint resumption.
- Common-prefix identity.
- Paired changed/unchanged exogenous streams.
- Preservation of all previous artifacts.

### Resource verification

- Exactly 900 conceptual committed updates per trajectory.
- Correct gradient-example counters.
- Correct memory capacity and resource accounting.
- Correct model-parameter counts.
- Finite losses, gradients and model states.
- Verification of all new raw-file hashes.

---

## 31. Protocol preparation and locking

Before reporting:

1. Prepare the mathematical specification.
2. Describe the exact experimental interventions.
3. Establish the common protection-set rule.
4. Establish the historical-memory policy.
5. Establish the three update mechanisms.
6. Establish the model initialization and shared acquisition procedure.
7. Select and lock development and reporting environments.
8. Fix hyperparameters and practical decision criteria.
9. Establish primary and secondary contrasts.
10. Establish resource accounting.
11. Write and run implementation tests.
12. Run a separate development preflight.
13. Lock the scientific source and protocol.

Do not inspect reporting outcomes before these requirements are satisfied.

If the proposed design has a material scientific weakness, explain the issue and revise it before reporting.

Document every design change.

Do not make silent post-hoc corrections based on favorable or unfavorable outcomes.

---

## 32. CPU and resource ceiling

Retain the existing CPU-first experimental workflow.

The first study should be feasible using the current local CPU setup.

Use a conservative profiling procedure before reporting.

Retain the two-CPU-hour experimental ceiling:

7,200 CPU-seconds.

Use at most two concurrent workers and one numerical-library thread per worker unless a different local configuration is explicitly justified.

Account for:

- Profiling.
- Preflight.
- Failed or interrupted experimental attempts.
- Reporting runs.
- Observer calculations included in experimental workers.

Preserve conservative dispatch reservations when an interrupted job has unknown resource consumption.

Do not silently discard failed computation from the budget.

No paid cloud computation, external GPU service or expensive infrastructure is authorized.

If the experiment cannot fit within the budget, reduce or redesign nonessential diagnostic overhead before reducing the scientific integrity of the primary experiment.

If necessary, report the blocker and stop.

---

## 33. Preflight requirements

Run a bounded preflight on separate development environments.

Verify:

- All update methods execute correctly.
- Historical protection becomes active after initial acquisition.
- Replay and A-GEM consume only permitted examples.
- Common prefixes are identical where required.
- No evaluator-only information enters training.
- All outputs are finite.
- The experiment records genuine gradient conflicts where they occur.
- The mathematical and numerical projection checks pass.
- Resource counters are valid.
- The conservative projected reporting budget remains below the ceiling.

The preflight is not an opportunity to tune parameters until GAUSE wins.

If there is little measurable conflict, report it. Investigate whether this contradicts the intended benchmark mechanism or merely reflects the chosen development states.

Do not alter the benchmark because a particular method performs poorly.

---

# PART VIII — Subsequent research roadmap

The following stages are planned, not authorized for immediate execution.

## 34. Stage 3 — M2 assignment stability and protected learning allocation

After analyzing Stage 2, investigate whether assignment stability and protection-aware learning potential add value.

Potential comparisons:

- Continuous competitive allocation.
- Persistent ownership.
- Periodic reassignment.
- Hysteresis.
- Frozen assignment.
- Protected-learning-potential allocation.
- Adaptive matching.

Use the selected M3 protection mechanism consistently across compared allocation policies.

Isolate switching frequency rather than simultaneously modifying the score, memory and update rule.

Do not assume that a switching cost previously calibrated for MSE-based matching is numerically appropriate for a different utility objective.

Select any necessary settings on separate development data.

---

## 35. Stage 4 — Population-aware retention protection

Proceed only if Stage 2 and Stage 3 establish sufficient motivation.

Investigate:

- Capability dependency.
- Redundancy.
- Explicit retention obligations.
- Static versus dynamic responsibility allocation.
- Controlled responsibility handover.
- Protection-aware learning freedom.

Develop a precise mathematical problem formulation before implementation.

Potential objective:

Minimize learning restriction and protection cost while maintaining required population-level capability coverage.

Identify conditions under which transferring responsibility could provide meaningful value.

Construct counterexamples in which:

- Protecting all experts unnecessarily limits learning.
- Apparent redundancy is unreliable.
- Transferring responsibility destroys the last useful capability.
- A capable replacement is not retrievable by the causal router.

Compare against strong fixed-responsibility and matching baselines.

Require separate approval before conducting this study.

---

## 36. Stage 5 — M4 functional expert state

Investigate whether improved expert-state estimates contribute to better allocation, protection or adaptation.

Candidate state information:

- Competence.
- Dependency.
- Uncertainty.
- Estimate freshness.
- Protected learning potential.
- Optimization readiness.
- Training frequency.
- Serving frequency.
- Actual reserved capacity.

Compare independent functional statistics with original normalized affinity.

Retain fixed-share EG as a bounded M4 hypothesis if it remains scientifically relevant.

Do not combine every statistic into another arbitrary weighted score.

Each state variable must have a justified downstream use.

---

## 37. Stage 6 — M5 adaptation and specialist renewal

Investigate causal drift detection and appropriate adaptation policies.

Compare:

- Continuous reassessment.
- Periodic reassessment.
- Drift-triggered reassessment.
- Hysteresis.
- Protected ownership changes.
- Selective capacity renewal.

Determine whether the system actually experiences plasticity loss before introducing unit reinitialization.

Keep responsibility release, affinity resetting, routing changes and neural parameter resetting as separate interventions.

Investigate recurring versus obsolete regimes under independently justified task dynamics.

Do not assume a detected change means the old capability has no future value.

---

## 38. Stage 7 — Modern modular architecture

After establishing a useful allocation and protection foundation, investigate:

1. Independent whole-model experts.
2. Shared backbone plus specialist experts.
3. Parameter-isolated experts.
4. Task-specific adapters.
5. Fine-grained reusable rank-one modules.
6. Fixed-capacity compositional expert libraries.

Use matched total stored parameter budgets.

Count frozen parameters, temporary components, routing parameters, masks and historical statistics.

Compare against protected monolithic and modular continual-learning baselines.

A larger or expanding expert bank is not directly comparable with a fixed-capacity population.

Do not equate sparse activation with fixed total storage.

---

## 39. Stage 8 — M1 and M6 integration

Investigate M1 only in settings with meaningful method-selection decisions.

Possible candidates include:

- Thompson Sampling.
- UCB variants.
- Discounted or sliding-window bandits.
- Learning-progress allocation.
- Other justified contextual or non-stationary policies.

Ensure the feedback assumptions required by each algorithm actually hold.

M6 should integrate only independently justified mechanisms.

Investigate interactions with a carefully chosen factorial or staged ablation design.

Do not perform uncontrolled architecture searches across every possible mechanism combination.

Freeze the selected architecture before final external evaluation.

---

## 40. Stage 9 — Independent validation and theoretical development

Only after establishing a sufficiently promising architecture should we investigate broader validation.

Potential directions include:

- Unequal task-family sizes.
- Unequal expert capacities.
- Different task recurrence frequencies.
- Unknown or partially observed task identities.
- Variable task duration.
- Abrupt and gradual drift.
- Different noise levels.
- Long-duration plasticity stress tests.
- Independently motivated public continual-learning benchmarks.

New environments must represent genuine scientific problems.

Do not engineer environments solely to defeat ordinary matching or make GAUSE win.

Mathematical investigation may include:

- Conditions for population-level capability protection.
- Bounds on local interference under projected updates.
- Feasible protected-learning directions.
- Assignment stability.
- Conditions for responsibility-transfer benefit.
- Uncertainty bounds for capability assessment.
- Capacity allocation.
- Long-horizon investment in developing learners.
- Constrained stochastic optimization.

The theory should be developed alongside the empirical investigation, with final claims based on supported mechanisms.

Do not claim general guarantees from synthetic empirical observations alone.

---

## 41. Future connection to world models and control

A potential downstream research direction is continual learning of modular world models under changing dynamics.

A fixed-capacity population could potentially maintain reusable knowledge about different dynamics regimes and redistribute learning and retention responsibilities as the environment changes.

Possible future model:

s_(t+1) = f_shared(s_t, a_t) + Σ_j w_j f_j(s_t, a_t).

The modular residuals might represent reusable differences in environmental dynamics.

Their physical interpretation would need experimental validation.

Potential research questions:

- Which dynamics capabilities should be protected?
- When can a dynamics expert adapt without harming future control?
- When does redundancy justify releasing a protected module?
- Can previously acquired dynamics be recombined for new control tasks?
- Does retaining a capability improve closed-loop performance?

Evaluation would need to include actual control consequences rather than prediction MSE alone.

Relevant foundations include compositional continual-learning world models and value-gradient-weighted model learning.

However, do not initiate pendulum, robot, reinforcement-learning or world-model experiments at this stage.

The existing GAUSE regression benchmark does not establish a control contribution.

---

# PART IX — Required deliverables

## 42. Architecture and research documents

Produce:

### ARCHITECTURE.md

Include:

- Original GAUSE architecture.
- Proposed Adaptive Modular GAUSE architecture.
- Responsibilities of each module.
- Prediction and training timing.
- M1–M6 mapping.
- Architectural diagrams.
- Implemented versus proposed components.
- Resource and information contracts.

### LITERATURE.md

Consolidate the important architectural insights from the previous reviews.

Identify the closest prior art and distinguish established techniques from potential research hypotheses.

### ROADMAP.md

Include:

- All research stages.
- Dependencies between stages.
- Scientific hypotheses.
- Decision criteria.
- Stopping conditions.
- Conditional future investigations.

### MATHEMATICS.md

Include:

- Common mathematical objective.
- Replay formulation.
- A-GEM derivation.
- Projection properties and limitations.
- Causal protection-set definition.
- Population-capability decomposition.
- Factorial interaction contrasts.
- Proposed future retention-responsibility formulation.

Clearly distinguish proven identities, conditional guarantees and untested proposals.

### PROTOCOL.md

Include the complete locked Stage 2 experimental specification before reporting.

---

## 43. Experimental deliverables

After executing Stage 2, provide:

- Full raw trajectories.
- Independent environment summaries.
- Per-task metrics.
- Model checkpoints where appropriate.
- Aggregate comparison tables.
- Paired confidence intervals.
- Factorial interaction analyses.
- Exact resource accounting.
- Verification results.
- Source and protocol locks.
- Complete test outputs.
- Reproduction instructions.
- Preserved failed preflight attempts and corrections.
- Final delivery manifest.

Produce publication-quality figures covering:

1. Cumulative online prediction error.
2. Acquisition performance.
3. Knowledge retention.
4. Drift recovery.
5. Served versus best-available capability.
6. Gradient conflict.
7. Protection activation frequency.
8. Retained gradient energy.
9. Assignment switching.
10. Per-environment paired effects.
11. Allocation-by-protection interactions.
12. Computational and memory trade-offs.

Use figures selectively. Every figure must answer a scientific question rather than merely duplicate a table.

---

## 44. Final Stage 2 report

Produce an extensive report explaining:

- What we changed.
- Why each modification was proposed.
- What the experiment actually isolates.
- Whether the mathematical implementation is correct.
- Whether knowledge protection improves the tested systems.
- Whether competition remains useful under protection.
- Whether stable matching remains preferable.
- Whether the population provides an advantage over the monolith.
- Whether protection restricts plasticity.
- Whether the new diagnostic evidence supports population-aware retention responsibility.
- Which results are positive, negative or inconclusive.
- What remains unresolved.

Include an independent recommendation on the next research stage.

Do not automatically recommend continuing every proposed mechanism.

---

# PART X — Authorization and stopping boundaries

## 45. Authorized immediate work

You are authorized to:

1. Inspect the existing GAUSE repository.
2. Consolidate the proposed Adaptive Modular GAUSE architecture.
3. Prepare the mathematical and experimental documentation.
4. Independently review and refine the proposed M3 factorial design.
5. Implement the four-system, three-update-rule experimental framework.
6. Implement experience replay and A-GEM-style protection.
7. Establish the common causal historical protection-set rule.
8. Implement the necessary diagnostics.
9. Run verification and regression tests.
10. Conduct bounded development preflight experiments.
11. Lock the protocol and scientific implementation.
12. Execute the 288-trajectory reporting experiment if the design and preflight are scientifically sound.
13. Analyze the results and prepare the complete deliverables.

Use the two-CPU-hour ceiling.

If a serious methodological issue cannot be resolved without materially changing the authorized research question, stop and explain the issue.

Do not force execution merely to complete the specified run count.

---

## 46. Unauthorized work

Do not yet implement or execute:

- Dynamic retention-responsibility transfer.
- A new functional expert-state allocator.
- New fixed-share affinity sweeps.
- Broad M2 or M4 optimization.
- Plasticity renewal or parameter resetting.
- Temporary expert training.
- New learned prediction routers.
- Hierarchical routing.
- Shared-backbone architectures.
- Expert expansion or merging.
- Rank-one expert banks.
- World-model experiments.
- Reinforcement-learning or control experiments.
- Large-scale external benchmarks.
- Full M1–M6 sweeps.
- GAUSE v5 development or release.

These are conditional future research stages.

Their authorization depends on the completed Stage 2 evidence and my subsequent approval.

---

## 47. Research-integrity requirements

Throughout this project:

- Preserve negative results.
- Do not tune on reporting environments.
- Do not introduce privileged information into deployable algorithms.
- Do not weaken strong baselines.
- Do not claim that published mechanisms are novel.
- Do not equate statistical concentration with useful specialization.
- Do not equate correct task grouping with retention.
- Do not equate one-step improvement with long-horizon learning value.
- Do not equate equal committed updates with equal computation.
- Do not treat evaluator-only best-expert selection as a causal routing policy.
- Do not change success criteria after seeing results.
- Do not introduce unnecessary architectural complexity.

If simpler established methods perform better, report that conclusion.

If the results motivate an architectural change, explain the underlying scientific mechanism before proposing another experiment.

I do not want to preserve the original GAUSE mechanism regardless of evidence, but I also do not want to abandon the broader population-learning problem prematurely.

Our commitment is to rigorous, organized and scientifically meaningful mechanism development.

---

## 48. Repository delivery

Develop the new investigation in isolated research files.

Preserve all previous implementations and experimental artifacts.

Use an isolated development branch where appropriate.

After Stage 2 is complete and verified, publish the completed research package to GitHub `main`, consistent with our established repository workflow.

Do not merge unresolved experimental failures, incomplete research packages or unverified changes.

Provide the exact final commit hash, changed-file summary, verification status and links to all principal reports.

Then stop.

Do not proceed to Stage 3 automatically.

---

# Final research instruction

The primary hypothesis for this new research phase is that useful continual-learning populations require coordinated mechanisms for:

**Stable learning allocation + knowledge-protected updates + transferable retention responsibility.**

Our immediate objective is to establish the knowledge-protection foundation through the controlled M3 factorial experiment.

Our longer-term objective is to determine whether dynamically distributing learning and retention responsibilities offers a scientifically meaningful advantage under fixed resource constraints.

We should be willing to retain, modify or replace individual GAUSE mechanisms based on mathematical reasoning, modern continual-learning literature and rigorous experimental evidence.

Please independently evaluate this directive, identify necessary corrections or methodological improvements, and proceed with the authorized Stage 2 investigation once its protocol is scientifically sound.