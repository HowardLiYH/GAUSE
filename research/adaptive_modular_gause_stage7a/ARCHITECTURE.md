# Architecture, information flow and protected dependencies

Proposed v1; no model/router implementation is included. Symbols below refer to observed capability/version keys, not hidden generator components. All references to future test behavior are requirements, not completed checks.

## Complete predictors

For input $x\in\mathbb R^{12}$, module $m$ of width $h_m$ has

$$
f_m(x)=v_m^T\tanh(W_mx+b_m),\quad
W_m\in\mathbb R^{h_m\times12},\quad b_m,v_m\in\mathbb R^{h_m}.
$$

There is no output bias. Packing order within each module is W row-major, b, v. Concatenate modules in increasing ID order. Each hidden unit uses 14 parameters. No trainable gate, output head, residual bypass or learned scale is added.

| ID | Module widths | Route IDs in fixed order | Route function |
|---|---|---|---|
| A | [32] | 0: {0} | $f_0/\sqrt2$ |
| B/E/F | [16,16] | 0: {0}; 1: {1} | $f_i$ |
| C | [8,8,8,8] | 0: {0,1}; 1: {0,2}; 2: {0,3}; 3: {1,2}; 4: {1,3}; 5: {2,3} | $f_i+f_j$ |
| D | [8,8,8,8] | 0: {0,1}; 1: {0,2}; 2: {0,3} | $f_0+f_i$, module 0 always shared |

The gain for A and width-8 initialization are derived in [MATHEMATICS.md](MATHEMATICS.md). Each C/D route has width 16 and 224 active parameters; A has 448. C offers six overlapping width-16 functions, not six independent width-16 networks. D imposes one common learned contribution on all three routes. A has a width-32 function at every input. Observed context remains part of every module's input. These are different constrained function families at equal stored parameter count.

## Causal state and four decisions

Maintain one EMA per **observed parent/version key and complete route**, initialized to 1.01. An unseen key has this exchangeable prior, no inherited route from its parent's other version, and no last training route. The fixed five-row schema is a storage allowance; keys are registered when their context is observed. A slot decoder may use the established public token encoding, but unseen rows supply only identical priors. No future identities, schedule, latent directions, evaluator queries or semantic family labels may be inputs to allocation. B/E retain their four-parent map with neutral priors for unseen parent/version slots to reproduce the historical baseline. Hidden component labels must never enter those maps.

Use current observations only; the environment object is never passed to a learner. For a round with observed key s and zero-based clock t:

1. **Observe context / finalize previous visit.** If the observed key changes, record the old visit's historical route as specified below. Update the parent's current-version pointer. This step uses no labels. A0 and A1 retain distinct rows, evidence and last-learning-route state.
2. **Serve before feedback.** Fix the serving route from the pre-round EMA. Choose an exact minimum. For ties, sort route IDs and select index `min(floor(u*k), k-1)` among k tied routes, with inherited `u = rng(initialization_seed,8400,t*5+s).random()`. A has one route. This also defines probe serving using the inherited evaluator-supplied clock convention. The chosen current prediction cannot depend on current training or quality targets.
3. **Permitted scoring.** Receive current y and the separate quality batch. Compute each complete route's pre-update MSE on exactly its first eight quality examples. Update only current row s: `ema = .8*ema + .2*loss`. A module's outputs may be cached once per batch and added for each route. All route-loss arithmetic is counted. Discovery/audit labels cannot score routes.
4. **Select learning path.** During t<100 use route 0. Otherwise B/E use preserved matching; A uses its sole route; C/D/F use the local rule below. Selection may use the updated scoring EMA but cannot read current training y, discovery/audit results or evaluator losses. Keeping quality feedback fixed while permuting training targets must leave this choice unchanged.
5. **Select update blocks.** Exactly the modules in the learning route are eligible to change. The serving route may differ. Compute the complete training-path MSE gradient on current 16 examples. For A-GEM form the restricted historical gradient below; SGD uses no historical examples. Project if required, globally clip the joint direction at 10, then commit once at learning rate .03. Increment one joint-commit count and one opportunity count per eligible module, including a zero direction. Also log which modules actually changed.
6. **Finish round.** Record post-update learning-path loss on the same scoring eight examples for diagnostics only; it does not refresh EMA. Append learning route to the rolling final-50 history; insert current training/discovery/audit observations under the preserved channel contract; advance clock. At every tenth completed update run the common assessment bookkeeping and read-only diagnostics. No observer result is fed back into serving, allocation or gradients.

Computing other complete-path losses on the current training batch is permitted as a counted trace-only observation after the serving decision. Neither their values nor their minimum may select the training route. Cache reuse cannot change operation order for the exact B/E parity test.

## Preserved matching versus common new selector

For B/E, maintain ownership o of four parents, initially [0,1,0,1]. Let $p(a)$ be the most recently observed version pointer for parent a, with the inherited neutral prior before observation. Choose map q minimizing

$$
\frac14\sum_{a=0}^{3}E_{p(a),q(a)}+0.1\frac14\sum_a1[q(a)\ne o(a)].
$$

B enumerates all six maps with exactly two parents per expert. E enumerates all fourteen nonempty binary maps. Preserve lexicographic enumeration and exact equality ties: keep the incumbent whole map if it is among minimizers, otherwise the first minimizing map. The current parent's mapped expert trains. Do not update o during the forced prefix. Preserve [Stage 5C allocator](../adaptive_modular_gause_stage5c/allocator.py) semantics exactly.

For C/D/F, let $\ell_s$ be the last training route for this version, initially −1. Choose

$$
r_{\rm learn}=\arg\min_{r\in\mathcal R}
\{E_{s,r}+0.1\,1[\ell_s\ge0\ \land\ r\ne\ell_s]\}.
$$

At an exact tie retain $\ell_s$ if minimizing; otherwise use lowest route ID. Save the chosen route, including prefix choices. Penalty is one path-change cost, not per changed module. There is no hard balancing, family prior, exploration noise or auxiliary loss. Route opportunities depend on observations, not privileged knowledge. The path rule deliberately differs from B/E's global parent allocation; F controls that difference. Compare C/F to assess segmentation under a common selector. D/C additionally changes mandatory sharing and available route count. Compare C/D against B/E as end-to-end systems, not pure architecture interventions.

Unknown/ambiguous version context is never imputed from evaluator labels. Training rejects it. Preserve the old evaluator-only unknown-version diagnostic: record `version_unknown`, uncertified status and the current observed parent pointer's causal-route fallback loss on the paired ambiguous A probes. This fallback is not version certification or access to the true version; never insert those probes or alter EMA. The locked reporting schedule itself supplies valid observed tokens. On a revisit, stale EMA remains stale until permitted scoring, so retrieval failure is measurable rather than hidden by evaluator routing.

## Historical routes and protection membership

On an **observed context change**, take the majority of the previous visit's final min(50, visit length) training-route IDs. A count tie selects the route used most recently among tied IDs, preserving the existing proxy. Store its route ID, module bitmask and finalization clock. Refresh only at the next such completed visit. Do not finalize using knowledge of a future schedule or an evaluator's boundary call. Terminal evaluation does not cause a learning-state finalization. An incomplete first visit has no finalized historical route; no replay is fabricated for it.

This is a proxy for a historically trained predictor, not proof of current competence or its only viable route. It does not track every route ever useful; route changes may overwrite useful dependency metadata. Report stored-route loss separately from current serving and population-best loss. No dynamic responsibility transfer, competence threshold, route migration or parameter snapshot is used to repair a weak proxy.

Let U be current eligible module blocks. Historical capability k is replay-eligible iff it differs from current s, has observed replay rows and a finalized historical route $R_k$, and $R_k\cap U\ne\varnothing$. Replay uses the **stored historical complete route with current weights**, not today's best/served route and not frozen old weights. All partner modules on that route contribute to forward prediction, including partners outside U. Different versions remain different protected capabilities even when they share a parent.

Preserve the sampler exactly: seven FIFO replay slots per capability; `rng(init_seed,8401,t)` draws five capability priorities then a 5×7 observation-priority array. Sort eligible capabilities by priority then ID. Within each capability sort occupied physical slots by priority with stable ties. Round-robin one row per eligible capability until exhausted or 16 rows total. Keep exact ordered sample IDs. There is no extra shared-module replay allowance. Broader overlap in D can change eligible membership and per-capability sample shares; report those counts rather than calling protection exposure equal.

For n selected rows and labels k(j), form

$$
m_U=\frac1n\sum_{j=1}^{n}\nabla_{\theta_U}
  (F_{R_{k(j)}}(x_j;\theta)-y_j)^2.
$$

Restriction to U occurs in differentiation; do not replace the old complete prediction by just its overlapping modules. Use sample-count weighting, not equal weights for unequal capability sample sizes. For B/E (and any single-route history fast path) concatenate selected rows in sampler order and call the preserved gradient routine, retaining exact baseline floating-point behavior. For heterogeneous historical routes, accumulate complete-path gradients in sampler order or deterministic route groups with documented rounding; the mathematical sample mean must match a direct per-example oracle within tolerance.

If no eligible samples or m=0, use ordinary SGD. Otherwise A-GEM projects the current joint gradient g only when its dot product with m is negative; normalize m safely as in the preserved update rule, without a denominator epsilon, then clip the projected joint vector. See [derivation and limitations](MATHEMATICS.md).

Example: old A uses S+E1, current B uses S+E2. Evaluate old A with both S and E1; its restricted gradient has a nonzero S block and zero E2 block. A's projection correction can act on S. Other protected capabilities can constrain E2, and subsequent **global clipping can scale E2** even if A alone supplied the constraint. It would be inaccurate to promise completely unchanged E2 learning. The shared module is a dependency common to paths, never an independent backup predictor.

## Retrieval, parameter survival and interpretation

A-GEM targets one sampled aggregate gradient. Cancellation between old capabilities, sampling error and nonlinear finite steps remain possible. Preserving parameters on a historical path does not force the causal selector to retrieve that path. Conversely a changed path may serve well despite a poor historical path. Measure all three losses on complete functions and keep these failure modes separate. No router-stability theorem, shared semantic decomposition or retention guarantee is assumed.
