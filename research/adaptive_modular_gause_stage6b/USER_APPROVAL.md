# Approval — Stage 6B and subsequent MoE architecture milestone

I have reviewed the completed Stage 6A investigation at commit `4b174dc853b9eda87db2cd35962ee6fc85e6df62`.

I approve execution of the proposed Stage 6B experiment in `STAGE6B_PROPOSED_PROTOCOL.md`, including its prospective retention-led criterion and 5% prediction-noninferiority margin.

## Stage 6B authorization

Proceed with the bounded 144-trajectory comparison of:

- Balanced matching + SGD, A-GEM and capability-specific GEM.
- Nonempty matching + SGD, A-GEM and capability-specific GEM.

Preserve the existing calibration benchmark, EMA, historical-recipient protection membership, versioned evidence, replay selection contract, learning rate, switching penalty and model capacity.

Use the proposed fresh seeds, exact baseline-parity checks, numerical solver verification, resource gate, ten-test Holm family and all twenty retention endpoints.

Retain the 7,200 CPU-second ceiling.

The purpose is to establish whether individual capability constraints can repair the A1 retention weakness without sacrificing the prediction benefits of nonempty allocation.

Preserve the distinction between sampled-gradient compatibility, independent distribution-level protection and actual finite-step retention.

Do not claim that Stage 6A's offline gradient calculations already establish a GEM retention benefit.

## Firm stopping condition

Stage 6B is the final standalone gradient-protection experiment before our modular architecture investigation.

Do not initiate further GEM variants, soft-constraint sweeps, replay-weight optimization, affinity development, EMA sweeps or other attempts to perfect the existing independent-expert architecture.

Complete, verify and publish Stage 6B to GitHub main, then stop for review.

## Next major milestone: Stage 7A

Regardless of whether Stage 6B succeeds, fails or produces mixed results, our next major priority is the substantive DeepSeekMoE-inspired architecture investigation.

Explicitly reference and use the architectural principles of:

- DeepSeekMoE: fine-grained expert segmentation and dedicated shared experts.
- Sparsely-Gated MoE: sparse conditional computation.
- Mixtral: multiple-expert composition.
- Switch Transformer: expert utilization and routing considerations.

Retain the four requested architecture comparisons:

1. Width-32 monolith.
2. Two independent width-16 experts.
3. Four width-8 experts with top-2 activation.
4. One shared width-8 expert plus three routed width-8 experts, with one routed expert activated.

The Stage 7A design must explicitly specify output composition, causal activation, training-block selection, protection of shared dependencies, initialization, routing overhead, total parameters and computational resource accounting.

Do not provide hidden latent components or task-family information to the routers.

Stage 7A must constitute an actual architectural investigation, not merely another literature review or a citation of DeepSeekMoE.

Stage 6B does not need to demonstrate superiority for Stage 7A to proceed.

Do not implement Stage 7A until its separate experimental protocol has been reviewed and approved.

Our goal remains the development of an effective resource-constrained modular continual-learning architecture, not the indefinite refinement of historical GAUSE mechanisms.
