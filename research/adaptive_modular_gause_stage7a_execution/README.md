# Stage 7A execution: fine-grained and shared modular continual learning

**Completed 30 November 2026 — stopped for review.** All 288 reporting trajectories and required verification are complete. No full prespecified overall-benefit criterion passed. The [user approval](USER_APPROVAL.md) authorizes the immutable [Stage 7A v1 protocol](../adaptive_modular_gause_stage7a/PROTOCOL.md). The earlier proposal's pending-approval wording is historical. This package implements actual composed scalar neural functions, not learned LLM routers. Every earlier implementation/result and the approved design remain intact.

Configurations are A: width-32 monolith; B: two width-16 experts with balanced matching; C: four width-8 modules with composed top-2; D: one width-8 shared plus one of three routed width-8 modules; E: nonempty matching; F: two width-16 experts using the same version-indexed selector as C/D. Each has 448 parameters and 14,336 evidence/manager bytes. Both SGD and A-GEM are included.

**Start here:** [complete report](REPORT.md), [recommendation](RECOMMENDATION.md), [measured resources](RESOURCES.md), [raw reporting results](results/reporting), [statistics and all guards](analysis/statistics.json), [figures](figures), [reproduction](REPRODUCE.md), [independent verification](verification/final_checks.json).

C with A-GEM improves prediction by 3.49% versus routing-matched F, but misses the 10% threshold and fails retention guards. D is 5.58% worse than C in prediction with A-GEM. Useful contributions and a D/E A1 retention benefit coexist with failed overall criteria. These are small synthetic architecture findings, not a validated superior algorithm. The unchanged proposal package remains the prospective design record; this execution package is the current status.

## Progress checklist

- [x] Archive the previous root README and record the final execution authorization.
- [x] Implement coupled initialization, all six forward paths, complete-path gradients and causal route selection.
- [x] Implement the exact packed state, historical dependencies, joint updates and online audit refresh.
- [x] Pass fifteen mathematical, causal, numerical, memory-tracing and statistical tests.
- [x] Complete all twelve preflight trajectories with the reporting diagnostics included.
- [x] Verify exact B/E learning parity on all 1,200 steps in four comparisons, including audit consumption and buffer contents.
- [x] Verify all twelve 100-step checkpoint continuations and initial acquisition equivalence where applicable.
- [x] Verify scratch limits and actual scoring/opportunity counters; pass the measured CPU gate.
- [x] Lock scientific source, analysis, tests, dependencies and approved protocol before opening fresh environments.
- [x] Complete the 288 fixed reporting trajectories once.
- [x] Analyze the eighteen-test Holm family and every one of the twenty retention endpoints.
- [x] Independently verify raw artifacts, geometry, endpoints, tests, guards and preservation.
- [x] Package figures, resource accounting, complete report and recommendation for GitHub main.
- [x] Stop for review; no Stage 7B or additional experiment is authorized.

[Verification plan](../adaptive_modular_gause_stage7a/VERIFICATION_PLAN.md), [preflight checks](verification/preflight_checks.json), [extra checks and environment](verification/preflight_extras.json), [resource gate](verification/preflight.json), [source lock](configs/source_lock.json), [reproduction instructions](REPRODUCE.md), [implementation notes](IMPLEMENTATION.md).
