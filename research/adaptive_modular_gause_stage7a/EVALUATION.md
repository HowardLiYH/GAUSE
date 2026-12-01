# Outcomes, mechanism diagnostics and prospective decisions

All definitions below precede any Stage 7A training. No endpoint may be replaced because another looks better. This remains a synthetic supervised study with observed context/version tokens; it cannot establish task-free routing, semantic disentanglement or closed-loop control performance.

## Complete-path losses and acquisition

For saved parameters θ and evaluator probe P_s of capability s, define $L_{r,s}(\theta)$ as mean squared error of **complete allowed route r**. Define population-best loss $B_s=\min_{r\in\mathcal R}L_{r,s}$, served loss $S_s=L_{r_{\rm causal}(s),s}$, and retrieval gap $G_s=S_s-B_s$. Evaluate all routes on the same probe. The minimum is an evaluator oracle, never a route-selection input, and benefits from a larger route set; report the full path-loss matrix and route count alongside it. Individual width-8 residual losses are not population-best capability.

Primary prediction outcome: mean of actual pre-feedback served training-batch MSE over updates 101–1200. Also report all-1200 MSE, per-visit/per-version MSE, trace-only minimum complete-path minibatch loss and serving gap. Separate initial A0 acquisition from later A0 recurrence, and A1 acquisition from its recurrence. Record losses at visit offsets **0,1,5,20,50,100**, with the same evaluator tie/random-clock convention as the preserved runner. Report first-acquisition level, acquisition area under the recovery curve, pre-return loss, return progress and final loss. A small forgetting difference can come from poor initial acquisition, so show both absolute endpoints.

Keep the established zero-predictor reference and descriptive 50%-of-zero acquisition/retention coverage measures. Report B, C and D individually as well as their inherited macro summaries. Mean outcomes must not conceal a damaged capability.

## Twenty retained guard endpoints

Visits below are zero-indexed; u is updates completed within the visit. Every row has **served and population-best** versions, giving exactly twenty endpoints. Use the existing [CAL_GUARDS definitions](../adaptive_modular_gause_stage5c/metrics.py).

| Group | Probe/measurement point |
|---|---|
| A0_after_B | A0 at (visit 1,u=100) |
| A0_after_A1 | A0 at (4,100) |
| BCD_after_A1 | Mean B,C,D at (4,100) |
| A0_before_return1 | A0 at (6,0) |
| A0_before_return2 | A0 at (10,0) |
| A1_before_return | A1 at (9,0) |
| BCD_before_returns | Mean of B at (5,0), C at (7,0), D at (8,0), B at (11,0) |
| final_A0 | A0 at (11,100) |
| final_A1 | A1 at (11,100) |
| final_BCD | Mean B,C,D at (11,100) |

For every candidate/reference contrast and environment, average the two initialization losses first. Each guard passes iff candidate loss − reference loss ≤ max(.01, .10×reference loss). A primary combined-benefit claim requires **all twenty guards in all twelve environments**. This is a prespecified operational harm screen, not a simultaneous population-level proof of noninferiority on twenty endpoints. Publish individual failures and their magnitudes, not just an aggregate pass rate.

## Primary comparisons and multiplicity

Use these six contrasts separately under SGD and A-GEM:

| Candidate/reference | Interpretation |
|---|---|
| C/F | Fine segmentation/composition under the common path-selector principle; route count also increases |
| D/C | Mandatory shared topology with three versus six paths; combined topology/route-set intervention |
| C/B | End-to-end fine-grained system versus established balanced matching |
| D/B | End-to-end shared system versus established balanced matching |
| C/E | End-to-end fine-grained system versus nonempty matching |
| D/E | End-to-end shared system versus nonempty matching |

This gives twelve primary prediction-reduction tests. The retention-led alternative is prospectively restricted to **D/E**, our central dedicated-sharing hypothesis against the strongest flexible reference, under each rule: add A1-before-return served reduction, A1-before-return best reduction and 5% prediction noninferiority. Six additional tests give **one eighteen-test Holm family**, not separate families chosen after outcomes. C/E retention results remain fully reported but do not receive an unplanned retention-led success claim. A and F versus B/E provide descriptive context; their unplanned favorable contrasts cannot substitute for a failed primary comparison.

For metric k, first average its two initialization values within environment e for each configuration. Relative effect is

$$
d_e=(\bar L_{{\rm candidate},e}-\bar L_{{\rm reference},e})/\bar L_{{\rm reference},e},\quad e=1,\ldots,12.
$$

Inference uses these twelve independent environment values, conditional on the two fixed paired initialization streams. Report absolute differences too. A nonfinite value, missing arm/seed or nonpositive denominator is a validity failure: stop the primary analysis, report it, and do not insert a denominator floor or discard that environment.

For reductions use a two-sided paired t test against zero, df=11. Report mean, SE, ordinary two-sided 95% interval and number of improving environments. For noninferiority test $H_0:E[d]\ge.05$ against $H_1:E[d]<.05$, use $p=F_{t_{11}}((\bar d-.05)/SE)$ and one-sided 95% upper bound. Exact constant vectors use SE=0: a reduction has p=1 at mean zero and p=0 otherwise; noninferiority has p=0 only for constant mean<.05. Direction and effect-size criteria still apply. Stable-sort the eighteen raw p values, apply Holm step-down at .05 and publish the complete table.

Also provide conservative simultaneous intervals: each of the sixteen reduction tests uses two-sided confidence 1−.05/18, and each of two noninferiority tests uses a one-sided bound with that confidence. Thus reduction quantile is $t_{1-.05/(2\cdot18),11}$, NI quantile $t_{1-.05/18,11}$. These Bonferroni displays do not replace the prespecified Holm decisions. All 12×12×20 = **2,880** primary environment/endpoint guard rows are published. Small n and multiple comparisons limit power; a failed gate is not equivalence or a universal impossibility theorem.

## Benefit criteria

A **prediction-led** benefit for one contrast/rule requires mean relative prediction effect ≤−.10, ordinary 95% upper bound<0, Holm p<.05, at least 8/12 improving environments, and every retention guard passing.

A **retention-led** benefit is available only for D/E under each rule. Both A1-before-return served and best must satisfy the same ≥10% reduction, 95%/Holm and 8/12 improvement criteria; prediction must pass its one-sided 5% NI bound and Holm test; all twenty guards must pass everywhere. This is a retained-capability level criterion, not evidence that a smaller forgetting gap alone repairs protection. Report A1 first-acquisition loss, recurrence recovery and final loss even if it passes.

A prediction gain with a failed guard is a **trade-off**, never overall improvement. A benefit under only one update rule is rule-specific; generalization across both tested protection contracts requires the corresponding criterion under both. To call a modular system better than the established systems, it must qualify against **both B and E** under the stated rule (D/E may use its prespecified retention-led route; its D/B comparison still needs the prediction-led gate). Any narrower successful comparison must be named as such. None licenses a general superiority or novelty claim.

## Diagnostic schedule and definitions

Store learner snapshots every ten completed updates, all visit boundaries and recovery points. On update indices 9,19,…,1199, observe the actual pre/post parameters, selected gradient/direction and replay IDs. Diagnostics are read-only, count toward runtime/RSS and use only fixed probes. They cannot influence the proposal, selector, memory membership or protection. Publish all phases; aggregate within initialization then environment, never treat checkpoints as independent replications.

- **Utilization and opportunity:** per-route serving/training counts, per-module inclusion, actual/nonzero update counts, longest idle interval, switching, eligible replay membership and per-capability selected rows. A module's appearance in multiple paths is not evidence of useful reuse. A shared module's 100% opportunity is mandated by architecture.
- **Retrieval versus survival:** served/best/stored-historical-route loss, serving/historical disagreement, stale-EMA age, and changes in these gaps. Keep version tokens separate. Unknown-version probes retain uncertified current-parent-pointer fallback diagnostics, never an oracle route or inserted learning evidence.
- **Cross-capability transfer:** for each previously observed inactive capability at each sampled update, evaluate the same historical route before and after the actual joint commit; report signed Δloss, positive damage and improvement separately. Also report population-best and served changes, which may involve route changes. Pre-first-visit best/served loss relative to the same run's initialized model is descriptive forward transfer; no isolated-training counterfactual is claimed. Faster recurrence versus first acquisition is descriptive reacquisition, not a randomized proof of transfer.
- **Gradient/finite-step distinction:** reconstruct selected replay aggregate and per-capability restricted gradients; compare current, projected and applied directions. On independent probes, compute restricted gradients only for previously seen inactive capabilities. Report sampled individual and aggregate conflicts, independent conflicts, and actual finite-step loss changes. Use a scale-aware tolerance of `1e-10*max(1, ||g||*||d||)` when declaring numerical sign violations, and publish raw values. Zero gradient cases are a separate denominator category. Do not infer retained competence from these signs alone.
- **Shared/routed interference:** for C/D, decompose the *actual committed parameter change* into its two active blocks. Evaluate old historical routes under pre-update θ, the full post-update θ, and two read-only hybrids with exactly one block's actual change applied. These frozen-state interventions never train another trajectory. Report Δ for each block and the residual interaction `Δjoint−Δblock1−Δblock2`; do not incorrectly add nonlinear damages or equate them with causal long-run retraining effects. In D name shared versus routed blocks; in C use block IDs without a shared semantic label. No-overlap changes should be zero within numerical tolerance.
- **Useful multi-capability contribution:** at each completed visit, fix each observed capability's served route before the ablation. For each module in that route, zero only its additive output, with all weights and route held fixed. Let removal cost be `loss_without−loss_full`; no renormalization or rerouting. Report signed costs and count a clearly useful contribution when cost exceeds max(.01,.10×full loss). Report the same matrix for historical routes separately; no significance/novelty claim is attached to this descriptive threshold. A module useful for at least two observed capability/version keys shows functional multi-capability dependence; also count distinct parents to avoid calling A0/A1 alone broad reuse. It does not prove that a latent component was recovered. A/B/E/F removal deletes a complete served predictor and is not directly comparable to a residual-module removal.

Module-removal and frozen-update diagnostics require no additional learning trajectories, but their forward passes and scratch state are charged. No latent-target regression, hidden-family clustering or evaluator-informed router is introduced. Any later semantic decomposition or matched-route-count training ablation needs a separate prospective approval.
