# Adaptive Modular GAUSE — Stage 5C: Flexible Learning Allocation

I have reviewed Stage 5A.1 at commit `5aa2a583a80f5acac8368a1bb28a730c837ad257`.

I agree with your recommendation to retain EMA as the working M2 estimator and conclude the current small-buffer estimator investigation.

Preserve the positive exploratory finding that the fixed EMA/discovery blend substantially improves dormant-capability comparative information. Do not interpret it as a validated routing, learning-allocation or retention-transfer policy.

I would now like to investigate the hard balanced ownership constraint independently.

## 1. Research objective

Our current matching allocator requires exactly two parent workloads per expert.

This constraint was originally appropriate as a strong baseline for four tasks, two equal-capacity experts and two balanced task families.

However, the constraint does not represent measured neural-network capacity. It may prevent useful allocation in environments with unequal task relationships, workloads or learning requirements.

The primary research question is:

Does relaxing the hard equal-task-count constraint improve continual learning while maintaining knowledge retention and avoiding harmful concentration of learning opportunities?

This is an architectural assumption that deserves direct testing.

Do not present flexible assignment itself as a novel algorithm.

## 2. Current architectural foundation

Retain:

- Two independent width-16 tanh experts.
- 448 total trainable parameters.
- EMA-based competence estimation.
- The existing causal prediction server.
- One committed parameter update per learning round.
- Ordinary SGD and historical-recipient A-GEM.
- Existing memory and assessment contracts for each benchmark.
- Separate learning, serving and protection responsibilities.

Do not implement new competence estimators, hybrid routing, affinity updates or retention transfer.

## 3. Allocation policies

Define the existing assignment objective as:

J(m) = mean_r C_(m_r,r) + τ × fraction of workloads whose assigned owner changes.

Keep this objective unchanged.

Modify only its feasible ownership-map set.

### Policy A — Hard balanced matching

Each expert must own exactly two of the four parent workloads.

Retain the existing six-map implementation and tie semantics.

### Policy B — Flexible nonempty matching

Allow each expert to own between one and three workloads.

The feasible ownership counts are 1/3, 2/2 and 3/1.

There are fourteen labeled maps.

### Policy C — Unrestricted matching

Allow every possible assignment of the four parent workloads to the two experts.

There are sixteen labeled maps, including 4/0 and 0/4.

An expert owning zero workloads remains in the model population and remains available for scoring and prediction serving. Do not delete, reset or disable it.

A later reassignment may give it new learning responsibility.

For all three policies:

- Preserve the same initial map.
- Preserve the switching-cost coefficient.
- Preserve current-feedback timing.
- Preserve persistent expert identities.
- Retain the incumbent when it ties for the minimum.
- Use the same deterministic identity-based ordering for remaining exact ties.

## 4. Mathematical investigation

Derive and verify:

A. The six, fourteen and sixteen feasible labeled assignment counts.

B. The set-inclusion relationship between the three feasible sets.

C. The fact that relaxing the constraints cannot increase the minimum same-state assignment objective.

D. The decomposition of unrestricted matching into independent per-workload ownership decisions.

E. The switching condition that a challenger must reduce estimated loss by more than τ to displace the incumbent under unrestricted matching, given the existing incumbent-preserving tie rule.

F. Counterexamples where hard balance excludes a useful allocation.

G. Counterexamples where unrestricted competence-based ownership concentrates updates in one expert and prevents another from acquiring useful capabilities.

H. Why a smaller same-state objective does not establish better future prediction or retention.

Distinguish optimization of estimated costs from the actual dynamics of learning.

## 5. Benchmark design

Use the two existing benchmark families.

Do not construct another synthetic environment or tune the task generator to favor flexible allocation.

### Benchmark A — Original balanced neural benchmark

Reuse the preserved Stage 2–3 benchmark:

- Four labeled tasks.
- Two hidden task families of two tasks each.
- Original generator and noise.
- ABCDABCDA schedule.
- 100 updates per visit.
- Both unchanged and changed-A conditions.
- 900 conceptual committed updates.
- Existing training and independent quality minibatches.
- Original historical-recipient protection rule.
- Historical 128-example memory allowance.
- Learning rate .1.
- Matching switch cost .03.
- EMA rate .2.

Use the established common initial A acquisition and metadata-only environment-balancing procedure.

### Benchmark B — Recurring versioned calibration

Reuse the Stage 5A benchmark:

- A0, A1, B, C and D capabilities.
- Four parent workloads.
- Exact frozen latent-function equations.
- Existing twelve-visit schedule.
- 1,200 committed updates.
- Observable version context.
- Separate version-indexed evidence.
- Existing scoring, discovery and audit data contract.
- Learning rate .03.
- Matching switch cost .1.
- EMA rate .2.
- The 14,336-byte evidence/state allowance.

Retain the current parent-workload ownership interface.

The latest-observed-version pointer continues to supply the parent workload's matching cost.

A0 and A1 remain separate capabilities for prediction scoring, historical evidence and protection.

Do not simultaneously change parent ownership into independent version ownership.

The unequal task relationships provide the motivation for this experiment, but do not assume that any particular 3/1 assignment is optimal.

## 6. Settings and provenance

Explicitly lock the configuration for each benchmark.

Stage 5A previously used different learning-rate and switching-cost values from Stages 2–3 because of the configuration import chain.

That discrepancy is now documented.

Preserve the actual settings within each benchmark for this comparison.

Do not silently correct, harmonize or retune them.

Treat the two benchmark families as separate experimental contexts.

Differences between the families cannot establish the isolated effect of task structure, since feedback, memory, learning rate and switching cost also differ.

## 7. Experimental matrix

Cross the three allocation policies with:

- Ordinary SGD.
- A-GEM-protected SGD.

This gives six configurations per environment, initialization and return condition.

My proposed reporting design is:

Original benchmark:

12 fresh environments × 2 initializations × 2 return conditions × 6 configurations = 288 trajectories.

Calibration benchmark:

12 fresh environments × 2 initializations × 6 configurations = 144 trajectories.

Total: 432 reporting trajectories.

Audit previous seeds and lock fresh environment and initialization selections.

For the original benchmark, select four environments per hidden pairing stratum using metadata only.

For calibration, select independent environment seeds without inspecting model performance.

Do not manufacture arbitrary calibration strata merely to reuse the old statistical procedure.

Use previously observed environments for implementation checks and bounded preflight.

No hyperparameter tuning or broad constraint sweep is authorized.

## 8. Verification requirements

Verify:

- Exact trajectory parity for balanced matching against the corresponding preserved benchmark implementation.
- Correct feasible-map enumeration.
- Correct switching penalties.
- Old-map preservation under exact ties.
- Equivalence of unrestricted enumeration and the analytical separable solution.
- Expert-identity permutation invariance where applicable.
- Exact common acquisition prefixes.
- Causal prediction before current-target access.
- Correct version-pointer timing.
- Correct historical protection membership.
- Correct replay sampling and A-GEM projection.
- Identical permitted observations and memory allowances.
- Exact checkpoint continuation.
- No evaluator leakage.
- One committed parameter update per round.
- Correct resource accounting.

Do not introduce a hidden exploration rule for unrestricted matching. If one expert becomes persistently idle, that is an important experimental outcome.

## 9. Evaluation

Retain the established causal prediction, retention and recovery measurements.

Add allocation-specific diagnostics:

- Frequency and duration of 2/2, 3/1, 1/3, 4/0 and 0/4 ownership.
- Actual committed updates received by each expert.
- Expert training utilization.
- Prediction-serving utilization.
- Reassignment frequency.
- Within-visit recipient switching.
- Coverage of acquired capabilities.
- Population-best versus served prediction loss.
- Historical protection-set composition.
- A-GEM projection frequency and retained gradient energy.
- Acquisition progress of previously undertrained experts.
- Cases where a concentrated allocation harms adaptation or retention.

Distinguish number of owned tasks from number of actual gradient updates.

Neither statistic directly establishes how many parameters are required to retain a capability.

For the calibration benchmark, separately measure A0 and A1:

- First acquisition.
- Recurrence performance.
- Forgetting.
- Population capability.
- Causal served performance.

Preserve old-version retention requirements. Do not silently declare A0 obsolete after learning A1.

## 10. Statistical and practical decision criteria

Predefine a focused primary comparison family:

- Flexible nonempty versus balanced matching.
- Unrestricted versus balanced matching.

Compare each under the same update rule and benchmark condition.

Treat flexible versus unrestricted as a secondary contrast unless there is a prospectively justified reason to include it in the primary family.

The independent experimental unit remains the environment.

Average initializations within environments before inference.

Report:

- Paired relative prediction effects.
- Absolute prediction outcomes.
- Environment-level results.
- Appropriate uncertainty intervals.
- Multiple-comparison adjustment.
- Retention guards.
- Resource differences.

Retain the established 10% practical prediction-benefit criterion and the environment-level protected-capability tolerance of max(.01, 10% of the reference loss), with the precise versioned retention endpoints locked prospectively.

For twelve environments, retain the requirement that at least eight improve. Apply the previous pairing-stratum requirement only where the original benchmark's actual strata exist.

Do not change the completed Stage 2–5A.1 criteria retrospectively.

The new study remains a controlled synthetic mechanism investigation.

A failure to demonstrate superiority is not proof of equivalence.

## 11. Interpretation

If flexible matching outperforms balanced matching on the calibration benchmark, investigate whether its benefit corresponds to useful unequal task grouping.

If flexible matching harms the original balanced benchmark, report the trade-off rather than selecting a universally superior policy.

If unrestricted matching concentrates learning in one expert and performs poorly, determine whether this reflects loss of exploration, forgetting, inadequate future learning investment or another measured mechanism.

If unrestricted matching performs well despite concentration, report that result without assuming balanced specialization is necessary.

If neither relaxed policy provides meaningful benefits, retain balanced matching as the working reference and conclude this particular allocation-constraint question.

Do not automatically implement soft load-balancing penalties or conduct another M2 hyperparameter sweep.

## 12. Capacity-aware allocation remains a future question

Do not claim that flexible matching is genuinely capacity-aware.

A later capacity-aware method would need an operational measure of:

- Available parameter resources.
- Protected parameter directions.
- Shared representations.
- Expected learning requirements.
- Workload frequency.
- Interference.
- Capacity needed for future tasks.

These quantities may be nonadditive and uncertain.

Do not invent an arbitrary capacity-demand score and include it in the matching objective.

Provide a conceptual assessment of whether the results justify later capacity-aware development, but do not implement it now.

## 13. Research and implementation boundary

You are authorized to independently review this proposed experiment, prepare the exact protocol, implement the feasible-set intervention, verify baseline parity, conduct bounded preflight and execute reporting if the design is scientifically sound.

Use the established CPU-first workflow and a total 7,200 CPU-second ceiling, including tests, profiling, failed attempts, reporting, analysis and verification.

Profile before reporting.

Preserve all previous research artifacts.

Use an isolated research directory and clearly separate the new policies from historical implementations.

If a material methodological or resource problem cannot be resolved without changing the research question, stop and report it.

Do not authorize:

- Further M4 estimator sweeps.
- Hybrid-based allocation or routing.
- New affinity mechanisms.
- Dynamic responsibility transfer.
- Active capability migration.
- New protection methods.
- Soft-balancing parameter sweeps.
- Expert expansion.
- Compositional architecture implementation.
- Plasticity renewal.
- World-model or control experiments.
- GAUSE v5 release.

## 14. Deliverables and stopping point

Produce:

- Mathematical specification.
- Independent design review.
- Locked scientific protocol and configurations.
- Baseline-parity verification.
- Tests and profiling.
- Complete reporting artifacts.
- Allocation and utilization diagnostics.
- Prediction and retention results.
- Statistical comparisons.
- Resource accounting.
- Final independent recommendation.

Update the README and progress checklist honestly.

Publish the completed verified package to GitHub main, provide the exact commit hash and stop.

After this investigation, reassess whether selective knowledge protection or fixed-capacity compositional expert architecture is the more meaningful next research direction.

We should not spend the remainder of the project repeatedly refining the same M2 or M4 mechanism without substantive evidence.

Our goal remains a useful resource-constrained modular continual-learning architecture, rather than preserving balanced matching, competitive affinity or responsibility transfer regardless of evidence.