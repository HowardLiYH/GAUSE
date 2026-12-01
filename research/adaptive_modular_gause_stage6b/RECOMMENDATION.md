# Final protection-branch recommendation

**Conclude Stage 6B and move the research priority to Stage 7A's actual modular architecture investigation.** Do not run another standalone protection variant or tune the existing independent-expert architecture. The [user's stopping condition](USER_APPROVAL.md) applies irrespective of these results.

Capability-specific GEM does what its mathematical constraints promise at the sampled first-order level, but it **does not pass the approved A1 protection-repair criterion**. Compared with nonempty A-GEM, nonempty GEM has a mean paired A1-before-return improvement of only **0.62% served and 0.79% population-best**, with intervals crossing zero and Holm-adjusted p-values of 1.00. The required practical improvement was 10% for both outcomes. It also fails at least one protected endpoint in **3/12 environments**. Balanced GEM likewise fails its direct repair criterion and a retention guard in 1/12 environments.

Prediction under nonempty GEM is **1.33% worse** than nonempty A-GEM (95% CI 0.86–1.80%), worsening in eleven of twelve environments. It passes the approved **5% noninferiority margin**, because that test allows a bounded deterioration; passing noninferiority is not a claim of equality, improvement or no harm. Balanced GEM has the analogous 1.01% deterioration while also passing noninferiority.

There is a positive result worth preserving: nonempty GEM remains **19.39% better in causal prediction than balanced A-GEM**, with all twelve environments improving and the prediction-benefit gate passing. But it fails retention guards in **10/12 environments**, so it does not establish the desired combined prediction-and-retention advantage. The useful flexible-allocation prediction effect survives; GEM does not repair its retained-capability weakness under this contract.

GEM's apparent reduction in the amount forgotten must also be interpreted against acquisition. Nonempty A-GEM ends first A1 acquisition at mean population-best loss .33295 and reaches .72689 before return; GEM starts that dormant interval worse, at .34839, and reaches .72309. Part of GEM's smaller acquisition-to-return increase therefore reflects weaker acquisition, rather than substantially better retained competence. Both absolute acquisition and retained losses remain necessary.

The new trajectories reinforce the distinction between three objects:

1. **Sampled gradient compatibility:** individual constraints are satisfied to numerical tolerance.
2. **Independent probe behavior:** approximately 60% of sampled dormant A1 update observations still have a conflicting probe gradient under nonempty GEM.
3. **Actual retention:** the prespecified A1 endpoints and complete guard set do not pass.

The experiment does not establish that cancellation was the dominant cause of cumulative forgetting, nor that GEM is generally ineffective. It establishes that this precise, capacity- and observation-controlled intervention did not deliver the intended repair in this benchmark. Sample mismatch, finite-step curvature, acquisition costs and changing trajectories remain distinct limitations; they are not invitations to another protection sweep.

Retain the existing results and reference arms without promoting GEM as a superior default. Preserve balanced matching as the working reference and nonempty matching as a prediction-promising comparator. SGD controls remain fully reported; no post-hoc SGD contrast replaces the ten-test family.

**Stage 7A should now be substantive architecture work.** Its reviewed protocol must resolve the four requested forward architectures, fine-grained segmentation, shared-plus-routed composition, causal sparse activation, update-block selection, shared-dependency protection, initialization and full resource costs. No hidden latent/family labels may guide routers. DeepSeekMoE, Sparsely-Gated MoE, Mixtral and Switch provide architectural principles, not inherited performance guarantees or established novelty. [Next milestone and concrete design requirements](STAGE7A_NEXT_MILESTONE.md).

Publish Stage 6B, stop for review, and begin Stage 7A implementation only after its separate experimental protocol has been reviewed and approved.
