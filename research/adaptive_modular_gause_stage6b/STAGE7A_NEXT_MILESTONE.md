# Next milestone: substantive modular architecture

Stage 6B concludes the standalone gradient-protection branch, regardless of outcome. No additional GEM variant, soft-constraint, replay-weight, EMA or affinity sweep follows. Stage 7A is the next major research priority; its implementation requires a separately reviewed and approved experimental protocol. [User approval and stopping condition](USER_APPROVAL.md).

Stage 7A must build and compare actual modular neural architectures. A literature summary or adding an MoE citation to the existing independent-expert allocator does not complete this milestone. The preserved [Stage 6A roadmap](../adaptive_modular_gause_stage6a/ROADMAP.md) and [primary-source review](../adaptive_modular_gause_stage6a/LITERATURE.md) supply the design background.

## Required architectures

The current scalar tanh regressor with twelve inputs, hidden bias and no output bias uses 14h parameters at hidden width h. Retain all four requested arms:

| Arm | Stored expert parameters | Nominal active expert parameters | Required architectural distinction |
|---|---:|---:|---|
| Width-32 monolith | 448 | 448 | One common whole-network function |
| Two independent width-16 experts | 448 | 224 for one served prediction | Preserved whole-network comparator |
| Four width-8 experts, top-2 active | 448 | 224 | Two selected modules compose one prediction |
| One width-8 shared plus three width-8 routed experts; shared plus one routed active | 448 | 224 | Common computation combines with a selected reusable contribution |

These are expert-parameter counts, not claims of equal total models or equal computation. The existing whole-expert comparator scores both experts for allocation; the monolith activates twice the nominal hidden width of the sparse arms. Any router, head, auxiliary loss, replay calculation or protection operation must be charged separately.

## Architectural principles that must affect the implementation

- **DeepSeekMoE:** implement fine-grained expert segmentation and the dedicated shared-expert arm; measure whether sharing supports reuse or creates shared interference. [Primary paper](https://arxiv.org/html/2401.06066v1).
- **Sparsely-Gated MoE:** implement causal sparse conditional computation and measure routing utilization and starvation. [Primary paper](https://arxiv.org/html/1701.06538v1).
- **Mixtral:** implement actual multiple-expert output composition in the top-2 arm. Selecting a single whole-network answer would not test this principle. [Primary paper](https://arxiv.org/html/2401.04088v1).
- **Switch Transformer:** specify routing/dispatch and utilization accounting, including any balancing mechanism or routing cost. Token capacity in that literature is distinct from retained neural knowledge. [Primary paper](https://arxiv.org/html/2101.03961v3).

The proposed small scalar modules are an adaptation of these architectural principles, not a reproduction of the cited large language models or an inherited performance guarantee. Their combination is not by itself established novelty.

## Protocol decisions required before implementation

1. **Output composition:** give the precise scalar function for each arm, including additive or weighted combination, gate normalization, residual conventions, any extra head and all associated parameters. Avoid silently changing the output scale when two modules are activated.
2. **Causal activation:** define router inputs, timing, top-k selection, tie handling, utilization behavior and any permitted auxiliary objective. Route before seeing the current target. Use only permitted observed inputs/context and budgeted history; no hidden latent components, true task-family grouping, future identities or evaluator data.
3. **Training-block selection:** explicitly state which activated expert/router/head blocks receive a gradient, a projected gradient or no update. Separate prediction activation from learning allocation. One optimizer call can update different amounts of state, so count block updates and backward work.
4. **Shared-dependency protection:** define protection of the composed capability, its shared and routed dependencies, and any routing information needed for replay. A shared expert is not an independent backup copy. Record interference from shared versus routed updates without feeding evaluator gradients into the policy.
5. **Initialization:** fix hidden/output scaling, router/gate initialization, matched random streams and initial prediction/gradient-scale checks. Specify which differences are unavoidable consequences of the architectures.
6. **Resource accounting:** report total and active parameters, router/head parameters, optimizer and evidence state, masks/subspaces if any, temporary activations/gradients, scoring, forward/backward work, solver cost, CPU and RSS. Equal 448 expert parameters remain one explicit axis, not a substitute for full accounting.
7. **Identifiable evaluation:** lock prediction, positive transfer, acquisition, useful specialization, compositional reuse, old/new-version retention and shared-module interference measures. Include appropriate controls/ablations within an explicitly bounded approved design; more possible module combinations alone do not demonstrate reuse.

The next reviewable deliverable is a concrete protocol and architecture specification that resolves these choices, sets fresh evaluation seeds and stopping criteria, and passes a prospective resource estimate. Its separately approved implementation must include all four forward paths, routing/composition, training-block handling, protection bookkeeping and actual learning trajectories. Stage 6B superiority is not an entry requirement. No Stage 7A code or experiment is included in this package.
