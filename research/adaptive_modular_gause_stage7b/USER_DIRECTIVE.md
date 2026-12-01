# Adaptive Modular GAUSE — Stage 7B: Learned Sparse Routing

I have reviewed the completed Stage 7A investigation at commit `2ea33c1c5f687131f305f12143e20aaebedec10a`.

Preserve all Stage 7A evidence and the failed overall-benefit decision.

Fine-grained architecture C is our leading experimental modular candidate, but it is not a validated superior algorithm.

Mandatory shared architecture D demonstrated useful shared contributions but did not establish superiority. Preserve D as an architectural comparator rather than immediately launching a shared-expert refinement sweep.

## 1. Research objective

Investigate whether learned, input-dependent sparse routing can improve continual learning relative to our existing task/version-indexed EMA path selector.

This is the principal modern MoE mechanism that Stage 7A has not yet tested.

Use the architectural ideas of Sparsely-Gated MoE and DeepSeekMoE, and the continual-learning insights from Theory on Mixture-of-Experts in Continual Learning.

Do not merely introduce another historical competence score.

## 2. Preserve the existing findings

Explicitly retain:

- C's 3.49% A-GEM prediction improvement over routing-matched F.
- Its failure to satisfy the complete benefit criterion.
- Favorable A1 retention alongside worse early A0 retention.
- D's useful multi-capability shared contributions.
- D's unfavorable comparison against C.
- The route-count/topology confound.
- All resource and retrieval limitations.

Do not claim that learned routing will necessarily repair these problems.

## 3. Bounded routing-opportunity diagnosis

Before proposing new training, conduct a focused read-only analysis of the existing Stage 7A states.

Investigate:

- Served versus best complete-path loss.
- Retrieval errors at acquisition and recurrence.
- Whether different inputs within the same capability favor different routes.
- Route complementarity.
- Route utilization and module starvation.
- Whether routing errors or parameter-level capability deterioration account for the observed endpoint failures.

If using per-example evaluator-optimal routes, distinguish their optimistic target-informed loss from deployable causal performance. Where appropriate, use noiseless generator conditional means solely for evaluator diagnostics to avoid treating noise-fitting as useful routing opportunity.

Do not train a router on evaluator probes or supply evaluator-optimal routes to a learner.

This diagnosis should be a short component of Stage 7B, not another extensive standalone research stage.

## 4. Candidate learned router

Prioritize fine-grained architecture C.

Investigate a simple linear router with trainable scores:

z(x) = Wg x + bg.

Select two modules by top-2 scores.

Use differentiable weights over the selected modules and calculate the complete composed prediction loss.

A possible initialization-compatible composition is:

f(x) = 2 Σ_i p_i(x) f_i(x),

where p_i is the selected-module softmax probability.

Derive the complete gradients with respect to expert parameters and router parameters.

Specify top-k selection, deterministic ties, gate initialization, scaling and the treatment of route-selection discontinuities.

Do not assume hard top-k membership itself is differentiable.

Distinguish selected-set gradients from changes in the selected set.

Do not introduce noisy gating, several auxiliary balancing objectives or a large router hyperparameter sweep.

## 5. Causal learning and historical protection

Specify how a router can learn from actual observed examples while remaining causal before prediction.

Input-dependent routing may activate different module combinations within the same minibatch. Therefore, revise the historical-dependency contract explicitly rather than assuming one route ID per capability remains sufficient.

Investigate:

- Per-example prediction routes.
- Training-time route selection.
- Which expert blocks receive gradients.
- Router gradient updates.
- Historical router drift.
- Replay of historical examples under current versus recorded routes.
- Protection of complete historical prediction functions.
- Protection of trainable router parameters.

Review whether A-GEM can adequately protect the complete routed function when small changes in router scores alter discrete activation decisions.

Do not claim that protecting expert weights guarantees retrieval or that first-order router-gradient protection guarantees unchanged routing.

Use ordinary SGD and A-GEM as the established learning references. Do not reopen the standalone GEM investigation.

## 6. Fixed resource budget

A four-output linear router on twelve inputs with bias requires 52 additional trainable parameters.

Do not give the candidate free additional model capacity.

Review a width-7 modular architecture with:

- Four expert modules.
- 392 expert parameters.
- 52 router parameters.
- 444 total trainable parameters.

Retain an identical-width EMA control and the original width-8 C reference so that routing effects are not confused with the capacity reduction.

Retain the strong whole-expert comparators, especially E and F, and appropriate monolithic/balanced references for the proposed claims.

Specify which arms are matched in total capacity, expert capacity, active capacity and observation budget.

Count router computation, per-example dispatch, historical route metadata, replay, gradient work and temporary memory.

Preserve the fixed evidence-memory contract or propose a prospectively justified common repack.

Do not silently enlarge memory.

## 7. Continual router stability

Review Theory on Mixture-of-Experts in Continual Learning, including its assumptions and router-convergence result.

Investigate whether router stability is a relevant issue for our setting.

A later router-freezing or stabilization intervention may be justified, but do not automatically add it to the first learned-routing comparison.

First establish a conventional learned sparse-routing reference.

## 8. Experimental design

Use the existing recurring calibration benchmark for this initial investigation.

Prepare one focused experimental matrix with fresh independent environments, paired initializations and unchanged task generation.

Do not modify the benchmark to favor MoE.

Define a small set of primary comparisons and prospective prediction/retention criteria.

Retain all twenty established retention endpoints and distinguish A0 from A1.

Report actual sparse-routing computation, not merely active expert parameters.

A learned router should demonstrate meaningful decision, performance or resource benefits to justify its complexity.

Keep the CPU-first workflow and 7,200 CPU-second ceiling.

## 9. Stopping condition and next research milestone

Stage 7B should be the final focused routing investigation on the current small calibration benchmark before we reassess the entire architecture.

If learned routing is not justified by the diagnostic evidence, recommend concluding this branch rather than inventing additional routing heuristics.

If it is justified, prepare one implementation-ready prospective protocol for review.

After the eventual Stage 7B experiment, prioritize broader independent validation and the actual research contribution.

Do not indefinitely repeat incremental optimization on the same synthetic benchmark.

## 10. Authorization

I authorize the bounded saved-state diagnosis, focused primary-literature review, mathematical derivation and implementation-ready Stage 7B protocol design.

No new neural training is authorized yet.

Publish the proposed protocol and recommendation, then stop for approval.

Preserve all historical artifacts and update the roadmap.

Our objective is to investigate genuine input-dependent modular continual learning, not merely add MoE terminology or another heuristic allocator to GAUSE.