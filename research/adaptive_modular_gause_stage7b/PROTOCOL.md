# Stage 7B v1 proposed protocol: learned sparse routing

**Design for review, 1 December 2026. No implementation or new neural training is authorized.** The completed work in this package is the bounded saved-state diagnosis, primary-source review and protocol design authorized in [USER_DIRECTIVE.md](USER_DIRECTIVE.md). The next approval would authorize implementation, verification, a complete preflight and conditional execution of this single study. Publication does not grant that approval.

## Decision and scope

Propose one deterministic linear top-2 router for fine-grained C. The [diagnosis](DIAGNOSIS.md) finds substantial conditional-mean within-capability route complementarity, while ordinary fixed-route retrieval explains only some endpoint failures. This justifies a falsifiable experiment, not a prediction that a linear router can realize the oracle or repair retention. Retain all Stage 7A results and its failed overall-benefit decision.

Use the existing recurring calibration generator, input schema, noise, task order, observations, learning rate .03, clipping norm 10, EMA .2, switch penalty .1 where applicable, and 1,200 updates. No new benchmark, learned features, true components, hidden family labels, gate noise, auxiliary load-balancing/locality loss, gate freezing, optimizer momentum, router tuning sweep, GEM variant or post-failure rescue is included. Architectural inspiration is [mapped explicitly to primary sources](LITERATURE.md).

## Fixed matrix: eight architectures × two update rules

| ID | Architecture / selector | Expert parameters | Router parameters | Total trainable | Expert parameters active per input |
|---|---|---:|---:|---:|---:|
| A | Stage 7A width-32 monolith | 448 | 0 | 448 | 448 |
| B | Stage 7A two width-16, balanced matching | 448 | 0 | 448 | 224 |
| C | Stage 7A four width-8, EMA pair selector | 448 | 0 | 448 | 224 |
| D | Stage 7A shared width-8 + one of three routed width-8 | 448 | 0 | 448 | 224 |
| E | Stage 7A two width-16, nonempty matching | 448 | 0 | 448 | 224 |
| F | Stage 7A two width-16, common EMA selector | 448 | 0 | 448 | 224 |
| H | Four width-7, otherwise C's EMA selector | 392 | 0 | 392 | 196 |
| G | Four width-7, learned linear top-2 | 392 | 52 | 444 | 196, plus all 52 router parameters |

G/H matches expert width, initial expert parameters, path count, expert activation per input and available observations, but **not total trainable capacity**. G/C, G/E and G/F test systems under the same 448-parameter ceiling, not identical active or expert capacity. H/C exposes the narrower expert model's cost. Four unused slots in G and 56 unused slots in H remain unused; dummy weights are not counted as learned capacity. H is not allowed to spend the unused capacity on a hidden router, larger memory or additional updates. D remains a comparator with its route-count/topology confound; no shared-expert refinement is added.

Cross all eight with SGD and A-GEM, twelve fresh environment seeds **2523001–2523012** and two paired initialization seeds **2529001,2529002**: **384 reporting trajectories**. Use lexicographic environment, initialization, architecture (A,B,C,D,E,F,H,G), rule (sgd,agem) order. Preflight uses the established development environment 51001/init 51008 across all sixteen configurations, with exact A–F reference parity. New reporting seeds are excluded from prior metadata without generating them or observing performance. [Machine-readable proposal](configs/proposal.json).

## Exact candidate and initialization

[MATHEMATICS.md](MATHEMATICS.md) defines the complete gradients. Each module is scalar tanh regression with twelve inputs, hidden bias and output vector, no output bias. G uses logits `Wg x + bg`, selected-set softmax at temperature one and output `2 Σ p_i f_i`. Compute all four logits; select the two largest using descending score then increasing module ID. Sort selected IDs for storage and summation. Subtract the selected maximum for stable softmax. A nonfinite logit is a validity failure. No straight-through derivative of top-k membership is used.

Start from the same Stage 7A paired initialization pool. H/G retain the first seven hidden units of each of C's four eight-unit blocks, leaving their input weights/biases unchanged and multiplying their output weights by `sqrt(8/7)`. This preserves an initialization variance target in expectation, not sample-by-sample C equality. H/G expert arrays are exactly equal initially. Initialize G's `Wg` with `rng(initialization_seed, 8710, 0).normal(size=(4,12)) * (0.01/sqrt(12))`; subtract each column's four-row mean, and set `bg=0`. This breaks identical logit ties without label information, extra parameters or repeated stochastic gating. Keep that scale fixed; no calibration search. Conditional selected weights are near one-half, not exactly equal. Uniform scores give exact additive compatibility, as derived.

**G routes and learns from update zero.** It has no forced-route acquisition prefix, no warm-up freeze and no subsequent stabilization intervention. A–F retain Stage 7A behavior; H retains C's first-100-update training-route-0 convention. This is a deliberate consequence of replacing the complete selector with a conventional input-dependent learned router, and is a limitation: G/H compares the routing/allocation package, including cold-start behavior, not a pure intervention on gate weights after identical learned prefixes. Report first acquisition and all-1,200 MSE alongside the unchanged primary updates-101–1200 MSE. Do not claim exact G/H acquisition-prefix parity. A later cold-start ablation is not authorized here.

## Causality, feedback and protected functions

Before receiving current labels or quality feedback, freeze G's per-example top-2 IDs, probabilities and predictions from the current parameters. The current gradient uses those same decisions on the sixteen current examples. There is no second label-informed search for a better route. Different examples can select different pairs; the expert update mask is their union. All 52 router coordinates are eligible, while expert blocks outside that union remain bitwise unchanged. One joint clipped commit follows, with no second router optimizer step.

The same quality packet is available: eight examples for the established scoring/zero-reference bookkeeping, four discovery examples and four audit examples. G retains six **clamped-pair weighted** quality losses and EMA bookkeeping for diagnostics/assessment; these values never select G's paths or train its gate. Router and expert task-loss gradients use only the actual sixteen training examples. Thus G is not given additional label gradient steps. Discovery/audit results remain unable to affect routing, replay membership or gradients. Record both permitted and actually used observation channels.

For G, old tasks depend on the trainable router as well as experts. A single historical route per capability is insufficient. [PROTECTION.md](PROTECTION.md) specifies per-example recorded routes, current-function replay, full router-gradient protection, expert block restrictions and discontinuity diagnostics. The A-GEM half-space rule is unchanged; the historical function and eligible parameter set are explicitly revised. Broader replay eligibility is part of G's system-level intervention, not a matched-exposure causal isolation of routing. SGD uses no replay gradients. No GEM experiment is reopened.

## Evaluation and resource gates

[EVALUATION.md](EVALUATION.md) fixes four primary contrasts (G/H, G/C, G/E, G/F), separately under SGD/A-GEM: one **eight-test Holm family**. Retain the twenty established endpoint locations and guard tolerances, with an explicit definition of complete paths for weighted routing. Prediction benefit requires at least 10% mean reduction, uncertainty/multiplicity/direction checks and all guards in all twelve environments. No unplanned retention-led success alternative is added. A/B/D and H/C are descriptive controls, not substitutes for failed primary tests.

Every arm has a common **14,336-byte evidence/manager allocation**, unchanged 115 observation slots, at most 448 learned parameters and the same **65,536-byte explicit temporary-state ceiling**. A common reserve-only metadata extension stores 35 historical route IDs and probabilities in 175 already-reserved bytes. No observations are removed. Actual dispatch, gate forward/backward, complete-path scoring, historical work, unused blocks, temporary arrays, observer work, serialization, CPU, wall time and process RSS must be counted. [Exact layout and gate](RESOURCES.md).

[VERIFICATION_PLAN.md](VERIFICATION_PLAN.md) is mandatory before reporting. After separate approval, all sixteen full preflight configurations and parity/continuation/numerical/resource checks must pass. Require live charged CPU + `2 × 384 × slowest complete preflight CPU` + 1,200-second analysis reserve ≤ **7,200 CPU seconds**. Charge this diagnosis/design and all later failed attempts to the same ledger. Planning estimates are not a passed empirical gate. Stop for review on a failed gate; no silent arm, seed or diagnostic reduction.

## End condition

After a separately approved experiment, publish all source locks, results, guard failures, diagnostics, resources and a recommendation, then reassess the architecture and actual research contribution. Whether positive, negative or mixed, Stage 7B is the final focused routing investigation on this small calibration benchmark. Broader independent validation is the next decision, not an automatic additional calibration heuristic. This design publication ends at approval; it does not authorize implementation, training or Stage 7C.
