# Stage 7A: composed modular continual learning — proposed protocol v1

**Design prepared 30 November 2026. Awaiting final protocol approval. No Stage 7A neural implementation, preflight training or reporting experiment has started.** The [user directive](USER_DIRECTIVE.md) authorizes this design and publication, not execution. The completed [Stage 6B report](../adaptive_modular_gause_stage6b/REPORT.md) and its negative retention result remain unchanged.

The proposed experiment compares six actual neural architecture/routing configurations, each with 448 expert parameters, under SGD and A-GEM. Twelve fresh environments and two initializations give **288 proposed trajectories**. C and D compose two smaller functions in every prediction. This is the next architectural milestone, independent of whether standalone GEM succeeded.

Read the [protocol](PROTOCOL.md), [architecture and causal decisions](ARCHITECTURE.md), [mathematics](MATHEMATICS.md), [memory/resource contract](RESOURCES.md), [evaluation and statistical decisions](EVALUATION.md), [verification and implementation plan](VERIFICATION_PLAN.md), [mechanism-specific literature map](LITERATURE_MECHANISMS.md), and [methodological assessment](DESIGN_REVIEW.md). The [roadmap](ROADMAP.md) replaces pending Stage 7A planning descriptions as the current roadmap; earlier documents remain provenance.

## Checklist

- [x] Preserve the exact directive, completed Stage 6B evidence and previous root README.
- [x] Specify six configurations, additive composition, initialization and gradient scales.
- [x] Separate causal serving, learning-path choice, update blocks and protection dependencies.
- [x] Specify a common 14,336-byte state layout without reducing any example buffer.
- [x] Propose the 288-trajectory matrix, fresh-seed audit, CPU gate and stopping rules.
- [x] Specify all twenty retention guards, eighteen primary statistical tests and descriptive mechanism diagnostics.
- [x] Prepare independent methodological assessment and future verification requirements.
- [x] Verify design arithmetic, metadata, links, source preservation and proposal hashes: [static audit](verification/design_audit.json).
- [ ] Obtain final protocol approval. Publication of this proposal is not approval to execute it.
- [ ] Implement actual composed models, causal selectors and restricted historical gradients.
- [ ] Pass mathematical, causality, baseline-parity, continuation and resource-counter tests.
- [ ] Complete the bounded twelve-arm preflight and pass the empirical CPU gate.
- [ ] Lock implementation hashes before opening any reporting environment.
- [ ] Execute and verify the 288 reporting trajectories once.
- [ ] Publish all outcomes and stop for review; any Stage 7B requires separate approval.

## Reproduce the design checks only

From the repository root:

```sh
python3 research/adaptive_modular_gause_stage7a/audit_design.py
```

This standard-library script reads documents/configurations and historical metadata. It never imports a learner, constructs an environment, initializes a neural network or runs training. Its checks are not evidence that future implementation tests pass. [Proposal lock](verification/proposal_lock.json); [seed audit](verification/seed_audit.json). No execution command for Stage 7A exists yet.

The proposed designs borrow established architectural principles. Neither a successful static audit nor combining these principles with A-GEM establishes algorithmic superiority or novelty. This remains a synthetic supervised mechanism study, not world-model or closed-loop control validation.
