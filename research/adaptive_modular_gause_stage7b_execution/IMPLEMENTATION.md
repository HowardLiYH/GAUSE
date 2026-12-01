# Stage 7B implementation and contracts

The [approved v1 protocol](../adaptive_modular_gause_stage7b/PROTOCOL.md) at `ff0f28c7c6dc3fa9aec15d9e04a06182a902af79` is implemented in this separate package. Historical implementations and results are unchanged. [Execution approval](USER_APPROVAL.md) supersedes pending-approval wording in the preserved design documents; the copied proposal JSON is an immutable specification, not the current authorization status.

## Actual architectures

| Arm | Expert structure | Prediction / training allocation | Expert + router parameters |
|---|---|---|---:|
| A | One width-32 network | Scaled monolith | 448 + 0 |
| B | Two width-16 experts | Causal EMA serving; balanced matching for learning | 448 + 0 |
| C | Four width-8 modules | Sum of two modules; version-indexed EMA path selection | 448 + 0 |
| D | One shared and three routed width-8 modules | Shared module plus one routed module | 448 + 0 |
| E | Two width-16 experts | Causal EMA serving; nonempty matching for learning | 448 + 0 |
| F | Two width-16 experts | Version-indexed EMA path selector | 448 + 0 |
| H | Four width-7 modules | Same path selector as C, including its first-100 learning prefix | 392 + 0 |
| G | Four width-7 modules | Per-input linear top-2, selected softmax, joint task-loss update | 392 + 52 = 444 |

All use exactly 14,336 evidence/manager bytes and the same observed input/context schema. A–F reproduce every Stage 7A preflight learning step under both update rules. H/G start with identical expert weights: retain seven units from each coupled C block and rescale output weights by √(8/7). G starts its small centered linear gate immediately, without a forced prefix, noise, extra loss or frozen gate.

For G, with selected pair S(x), the actual output is `F(x) = 2 Σ[i in S(x)] p_i(x) f_i(x)`. Selection breaks logit ties by ascending module ID. A five-comparator network ranks four logits; the selected IDs are then ordered for stable storage. Only selected example/module rows are forwarded by the deployed predictor. The factor 2 recovers additive composition at equal selected probabilities.

For a batch of N observations and squared prediction error e, the expert derivative factor is `4 e p_i / N`. The selected-logit derivative is `2 e p_i (2 f_i − F) / N`. The code caches pre-feedback routes/probabilities but explicitly evaluates these derivatives; it does not detach the probabilities. Hard top-2 membership has no derivative at a branch change. Central differences test the smooth branches; a separate example demonstrates a discontinuous finite loss jump despite a zero local gradient.

[model.py](model.py) implements complete gradients and grouped sparse dispatch. [learner.py](learner.py) separates causal prediction, feedback, protection and the single joint commit. Learning rate .03, norm limit 10, EMA .2 and matching switch penalty .1 are unchanged. No additional optimization steps, momentum or trainable head are present.

## Current-function protection and historical records

G's current minibatch selects the eligible expert-block union. Only those expert blocks and the 52 gate coordinates can change. Two experts per input can therefore permit all four expert blocks in a sixteen-example batch. A-GEM may correct gate rows absent from today's selected pairs through the historical reference gradient.

Every completed inactive capability is eligible for G replay because it depends on the shared gate. The existing deterministic sampler selects at most sixteen rows. Each old row is evaluated using the **current complete routed function**, with its expert gradient restricted to today's eligible expert blocks and all gate coordinates retained. Recorded historical pairs/probabilities never supervise the gate or replace current routing. A–F/H retain their existing historical-path overlap contract.

The packed [state layout](configs/memory_layout.json) keeps all 115 observation slots (seven replay, eight discovery and eight audit per capability). It uses 175 formerly reserved bytes for each replay row's original pre-feedback pair ID and float32 lower-ID-member probability. Remaining reserve is ten zero bytes. A0/A1 stay separate. The metadata follows physical FIFO slots and observation IDs. Schema 2 declares the extension; no hidden numerical cache or old parameter snapshot becomes learner state.

The live learner has only a parameter vector and the packed state. Per-step routing counters, saved geometry, independent probes and observer summaries are evaluator artifacts. Checkpoints store every learner byte. Separate observer files retain their clocks and diagnostics; they are never restored into learning as extra evidence.

## What is evaluated

[observer.py](observer.py) records independent current-function loss, clamped weighted pairs, unweighted pairs, conditional-mean and noisy-target oracles, sign-bin routing, fixed-route removal, recorded replay drift, logit margins, membership flips, sampled/independent gradient signs and actual finite-step damage. Gate-only and expert-only hybrids are read-only evaluations of the same update. They are not extra trained variants.

G's minimum-mean **fixed-pair** loss is not a lower bound on dynamic served loss. Signed dynamic-minus-fixed values are preserved. Evaluator oracles use targets or conditional means and are never deployed. Module activation, removal-based useful contribution, semantic specialization and independent redundancy remain separate concepts.

The fixed schedule preserves 72 recovery evaluations, 144 learner checkpoints, twelve pre-visit states and 120 update-geometry records per trajectory. All five independent capability probes use 2,048 examples. Unknown A-version probes use the literal input gate, are marked uncertified and cannot update learner pointers or evidence.

## Architectural references and claim scope

This is a small scalar continual-learning adaptation of [DeepSeekMoE](https://arxiv.org/abs/2401.06066)'s segmentation/shared-expert principles, [Sparsely-Gated MoE](https://arxiv.org/abs/1701.06538)'s conditional computation and selected gate gradients, [Mixtral](https://arxiv.org/abs/2401.04088)'s composition, and [Switch Transformer](https://arxiv.org/abs/2101.03961)'s routing/utilization considerations. D preserves the dedicated shared-expert comparator; G adds conventional learned sparse routing to the small-module system. It does not reproduce their LLMs or training recipes.

[Theory on Mixture-of-Experts in Continual Learning](https://arxiv.org/abs/2406.16437) motivates measuring gate stability. Its assumptions and update dynamics do not establish convergence, retention or a benefit from freezing in this experiment. See the preserved [literature assessment](../adaptive_modular_gause_stage7b/LITERATURE.md) and [design limitations](../adaptive_modular_gause_stage7b/DESIGN_REVIEW.md).
