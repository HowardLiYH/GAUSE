## Additional roadmap instruction — MoE-inspired architecture development

Please retain the existing Stage 6A directive and its execution boundaries.

I would like to explicitly prioritize the subsequent investigation of modern MoE architectures, particularly:

- Sparsely-Gated MoE: https://arxiv.org/abs/1701.06538
- DeepSeekMoE: https://arxiv.org/abs/2401.06066
- Switch Transformer: https://arxiv.org/abs/2101.03961
- Mixtral: https://arxiv.org/abs/2401.04088

The two DeepSeekMoE principles I am particularly interested in are fine-grained expert segmentation and dedicated shared experts.

Our future architecture should investigate whether smaller reusable modules can improve continual learning relative to our current independent whole-network experts.

Please add these mechanisms explicitly to the research roadmap.

The proposed Stage 7A comparison should include:

1. A width-32 monolithic network.
2. Two independent width-16 experts.
3. Four width-8 experts with sparse top-2 activation.
4. One width-8 shared expert and three width-8 routed experts, with one routed expert activated.

These architectures initially target an equal 448-parameter expert budget. Any router parameters, additional heads, memory, temporary states and learning computation must be explicitly counted.

Investigate sparse activation, knowledge sharing, positive transfer, shared-module interference, compositional reuse and selective protection.

Distinguish prediction-time activation from training-time update allocation. Do not assume that every activated module must receive an unrestricted gradient update.

Do not provide true latent components or privileged task-family information to the proposed architectures.

The current Stage 6A work remains a bounded selective-protection diagnosis. If the evidence justifies GEM-style protection, propose one focused Stage 6B experiment. If the evidence does not justify it, proceed to a recommendation for the modular architecture investigation instead of launching another protection sweep.

Stage 7A must not depend on Stage 6B demonstrating superiority.

Do not implement MoE architectures, learned routers or shared experts during Stage 6A.

Update the roadmap to make substantive architecture development the next major research milestone after the current bounded protection investigation.

Our objective is not to indefinitely optimize the original GAUSE architecture. We want to determine whether modern modular neural architectures, combined with continual-learning mechanisms, can provide useful specialization, reuse, retention and adaptation under fixed resources.

Preserve all previous evidence and seek separate approval before beginning each new experimental stage.
