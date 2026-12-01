# Stage 6A recommendation

**Conclude Stage 6A. Propose one optional GEM experiment; keep modular architecture development as the next major milestone.** No new stage is authorized by this recommendation.

The observed failure is more specific than “A-GEM forgot A1.” A1's historical holder is usually still its best expert, A1 remains in version-correct replay, and its examples are sampled when that holder learns. Nevertheless, averaging historical gradients allows improvements on other sampled capabilities to offset harm to A1. This occurs in about 44% of eligible dormant A1 snapshots in nonempty A-GEM.

Individual constraints fix that sampled geometric failure, and their projected directions retain about 87.5% of ordinary first-order current descent in the focal window. An exploratory probe analysis shows lower positive predicted damage magnitude in 10/12 environments. These are meaningful reasons for **one focused causal test of the projection rule**.

The evidence is limited: individual projection does not reduce independent probe-conflict frequency, small replay/probe disagreement remains common, and first-order protection can miss finite-step damage. No GEM training trajectory has been run. We therefore cannot identify cancellation as the main cause of total A1 forgetting, predict that GEM will preserve the earlier prediction benefit, or call it a retention-safe allocator.

The [proposed Stage 6B protocol](STAGE6B_PROPOSED_PROTOCOL.md) changes only aggregate versus per-capability constraints, within balanced/nonempty × SGD/A-GEM/GEM. Its 144 fresh trajectories, unchanged observation/memory contract, full twenty-endpoint guards, ten-test Holm family and prospective retention-led criterion are fixed for review. Execution requires explicit approval. If the one test is negative or mixed, report the result and stop the protection branch; do not start another protection sweep.

No other protection method is better established by these observations alone. Finite-step constraints address curvature but still depend on sampled evidence; masks/subspaces introduce distinct state, compute and capacity assumptions. Their design ideas should inform modular architecture rather than be added simultaneously to rescue a result.

**Stage 7A does not require Stage 6B to be run or to win.** If time or interest favors architecture now, proceed to its design review instead. Its required comparison is the width-32 monolith, two width-16 whole experts, four width-8 top-2 modules, and one shared width-8 plus three routed width-8 modules with one routed active. Prioritize DeepSeekMoE's fine-grained segmentation and dedicated shared experts, while separating activation, training allocation and protection. Count all router/head parameters, persistent evidence, temporary state and learning computation; permit no privileged latent/family labels. [Detailed roadmap](ROADMAP.md), [literature and limitations](LITERATURE.md).

Balanced matching remains the working reference. Nonempty matching's Stage 5C prediction benefit and failed retention gate remain intact. Stage 6A is an offline mechanism study and design package, not a new superior algorithm, an established novelty claim or a GAUSE v5 release. Publish this package, update the checklist, and stop for the user's next-stage decision.
