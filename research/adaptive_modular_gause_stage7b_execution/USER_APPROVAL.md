# Final execution approval — Stage 7B learned sparse routing

The user reviewed protocol commit `ff0f28c7c6dc3fa9aec15d9e04a06182a902af79` and explicitly approved implementation, verification, measured preflight and conditional reporting. This approval supersedes the design package's historical pending-approval wording without changing its scientific specification.

> I approve the Stage 7B v1 protocol for implementation, verification, measured preflight and conditional reporting execution.

Retain all A–F, H and G architectures under SGD/A-GEM, twelve fresh environments and two paired initializations (384 trajectories). Implement G's four width-7 modules, 52-parameter linear gate, per-input top-2 and selected-softmax complete-loss derivatives, 444 total weights, one joint commit and causal pre-feedback prediction. H and all six historical baselines remain.

Complete every specified check, particularly exact A–F parity; expert/gate finite differences away from boundaries; separate discontinuity tests; selected-probability derivatives without detachment; minibatch normalization; inactive expert zeros; complete current-function replay including router gradients; per-example historical records; versioning/causality; continuation; exact memory/capacity.

Preserve cold-start, capacity, replay and weighted-fixed-path limitations. Dynamic loss may be below every fixed-pair loss. Report weighted/unweighted paths, actual diversity/starvation, drift/flips, retention and computational work. An evaluator oracle is not a deployable gate.

Retain the eight-test Holm family, twenty endpoints, 1,920 guards and 10% practical margin. Run all sixteen full preflight configurations. Continue the single 7,200-CPU-second ledger including the already charged 193.953552 seconds. Reporting requires every verification and empirical CPU gate to pass; on failure stop for review without reducing the matrix or diagnostics.

> Complete the approved implementation and experiment once, verify all findings, publish the full package to GitHub main and stop for review.

No additional router variant, noise/balancing objective, router freeze, EMA/affinity refinement, GEM variant, shared-expert sweep or new benchmark. This is the final focused routing experiment on this calibration benchmark. Do not automatically start Stage 7C. Subsequent contribution consolidation and independent validation need their own decision.
