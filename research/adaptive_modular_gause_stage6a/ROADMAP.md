# Roadmap: bounded protection diagnosis → modular architecture

**Substantive architecture development is the next major research milestone.** Stage 6A is a bounded offline diagnosis. At most one focused Stage 6B protection experiment may be proposed if the evidence motivates it. Stage 7A does **not** require Stage 6B to demonstrate superiority, or even to be run. Every new experimental stage requires separate approval. This roadmap extends the preserved [original research plan](../adaptive_modular_gause/USER_RESEARCH_PLAN.md) under the [new instruction](USER_ROADMAP_ADDITION.md); it does not rewrite prior results.

```mermaid
flowchart LR
    A[Stage 6A: offline diagnosis and design] --> B{Evidence motivates one GEM test?}
    B -->|Yes: propose; await approval| C[Optional Stage 6B: one bounded factorial]
    B -->|No: no protection sweep| D[Stage 7A architecture design and approval]
    C -->|Any outcome; no superiority prerequisite| D
    D -->|Separate experimental approval| E[Four fixed-budget architecture comparisons]
```

## Mechanisms to borrow and questions to test

The intended adaptation is a small continual regression architecture, not a scaled-down claim to reproduce an LLM. Sparse routing, shared modules and fine segmentation are established ideas. Their benefit under a fixed small capacity and recurring versions remains a question.

- **Sparsely-Gated MoE:** input-dependent sparse combinations and explicit utilization monitoring motivate a causal activation interface. Its noisy gating and balancing losses are mechanisms to review, not extra mechanisms to add automatically. [Paper](https://arxiv.org/html/1701.06538v1).
- **Switch Transformer:** top-1 routing motivates a simple routed branch and careful counting of router gates, capacity limits and dispatch work. The paper's batch/token capacity is not a measurement of retained neural knowledge. [Paper](https://arxiv.org/html/2101.03961v3).
- **Mixtral:** two selected experts contribute to one prediction. This motivates composing two small modules rather than selecting a single whole-network answer. It does not itself supply a continual-learning protection rule. [Paper](https://arxiv.org/html/2401.04088v1).
- **DeepSeekMoE:** prioritize **fine-grained segmentation** and **dedicated always-active shared experts**. Reducing per-expert width while increasing selected modules offers more combinations; separating shared computation may reduce duplicated learning. Whether the shared component becomes an interference bottleneck must be measured. [Paper, §§3.1–3.2](https://arxiv.org/html/2401.06066v1).

MoRAM, GRAPA, SAME, PRISM, HAT and related isolation/subspace methods provide the accompanying continual-learning context. Their relevant assumptions, costs and reading limits are recorded in [LITERATURE.md](LITERATURE.md). A shared component is a common dependency, not an independent backup copy of a skill.

## Required Stage 7A architecture comparison

For the current 12-input, one-hidden-layer tanh scalar regressor, with hidden bias and no output bias, a width-h module has 12h input weights + h hidden biases + h output weights = **14h parameters**. Thus all four requested designs have 448 **expert** parameters:

| Architecture | Expert parameters | Prediction-time active expert parameters | Composition to specify at design review |
|---|---:|---:|---|
| One width-32 monolith | 14×32 = 448 | 448 | One shared whole-network prediction |
| Two independent width-16 experts | 2×14×16 = 448 | 224 for a selected prediction | Preserved whole-expert comparator; its scoring may still evaluate both |
| Four width-8 experts, sparse top-2 | 4×14×8 = 448 | 224 | Two small modules contribute to a common scalar output |
| One width-8 shared + three width-8 routed experts; activate one routed | (1+3)×14×8 = 448 | 224 | Always-active shared contribution plus one selected routed contribution |

“Active parameters” counts participating expert parameters, not total FLOPs or gradients. A width-32 monolith has twice the nominal active hidden width of the sparse arms. The whole-expert comparator currently scores both networks before allocation, so sparse prediction does not automatically imply sparse learning computation. Both parameter and compute comparisons must be reported explicitly.

A linear input router with bias would add (12+1)×4=52 parameters for four routed experts, or (12+1)×3=39 for three routed experts. These are **accounting examples, not approved router implementations**. Such designs would contain 500 or 487 total trainable parameters, not 448. A learned two-expert router would add 26; the current EMA interface has different persistent-state and scoring costs. Any final total-parameter claim needs an explicit common budget or matched overhead controls. Do not hide router weights by labeling only expert weights “the model.”

Scalar additive module outputs could avoid a new learned head. Weighted sums, gate normalization, hidden/output initialization scaling and any learned heads must be specified before implementation: these change the function class and optimization. The four arms alone compare meaningful architectures but do not cleanly isolate every cause, because granularity, combination count and mandatory sharing differ. Four-top-2 versus shared-plus-one is the most direct mandatory-sharing contrast; two-width-16 versus four-width-8 tests granularity/composition jointly.

## Activation, learning and protection are separate interfaces

For each input, define an activation set A(x) before accessing its target. This determines which modules contribute to prediction. After permitted feedback, define which parameter blocks may receive updates and which historical dependencies constrain those updates. A module may contribute to the output while frozen, projected or otherwise selectively protected. Activation does not authorize an unrestricted gradient.

The Stage 7A design must separately state whether the optimizer performs one joint commit across selected blocks or one selected-block update. These are different computation and learning opportunities. A single optimizer call is not a matched amount of learning if one architecture backpropagates through twice as many parameters. Router updates, gate gradients, losses on inactive modules, scoring, replay and protection calculations all belong in the ledger.

Only observed input/context, past feedback and explicitly budgeted state may drive activation or training. No true latent h-components, hidden family labels, oracle grouping, future task identity or evaluator gradients may enter the architecture. Observable A0/A1 version context, if retained, is common to all arms. Evaluator access is solely for retrospective diagnostics.

## Questions and measurements to lock before Stage 7A

1. **Sparse activation:** total versus active parameters, routing cost, observed expert use, actual update counts, idle episodes and causal prediction quality.
2. **Knowledge sharing and positive transfer:** performance on new or returning capabilities after related learning, with common data budgets and appropriate reference arms. Routing correlation or similar weights alone do not establish transfer.
3. **Shared-module interference:** old-capability loss changes attributable to updates in shared versus routed blocks; distinguish local gradient evidence from finite-step behavior. A shared dependency can affect every composed capability at once.
4. **Compositional reuse:** useful combinations across observed capabilities, retrieval success and ablations of individual modules. More possible combinations do not prove useful reusable factors; latent-factor identities are never supplied.
5. **Selective protection:** protect a capability's joint composed function and its dependencies, not merely the module that received the last update. Specify replay routing and any stored historical gate/context state within the same memory contract.
6. **Retained adaptation:** causal prediction, acquisition, separate A0/A1 intermediate and final retention, B/C/D recovery and all per-environment harms; keep previous endpoints visible.
7. **Resource fairness:** routers/heads, model and optimizer state, evidence/masks/subspaces, temporary activations and gradient matrices, forwards/backwards, solver work, CPU and peak RSS. Equal expert parameters are one comparison axis, not a substitute for this ledger.

## Approval boundaries and completion criteria

Stage 6A finishes with the offline report, mathematics, literature, conditional protection protocol and this roadmap. No new neural training or MoE implementation occurs here. If GEM is motivated, submit the single Stage 6B protocol for separate review. If it is not motivated, recommend moving directly to Stage 7A design; do not introduce another weighted score or protection sweep.

The next Stage 7A **design** must make output composition, causal routing, training-block updates, common protection controls and full resource accounting concrete and reviewable. Its eventual experiment requires a separately approved protocol, seed split, stopping criterion and budget. Positive Stage 6B results are useful information, never an entry requirement. Negative results should narrow the protection assumptions and allow architecture work to proceed.

The objective is resource-constrained modular continual learning with useful specialization, reuse, retention and adaptation. Preserving the original GAUSE architecture or extending M2/M4 indefinitely is not a success condition.
