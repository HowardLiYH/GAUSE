# Verification and provenance

The final combined invocation passed **102 tests in 14.41 seconds**: 44 supplied `mechlab` tests, 25 preserved linear-pilot tests and 33 neural tests. See [the exact output](results/tests_final.txt) and [neural test source](tests/test_neural.py).

The neural tests check analytical gradients against finite differences for tanh/ReLU/mixed models; exactly matched trainable parameters; shared-parameter interference; paired changed/unchanged streams; balanced matching and hysteresis; deterministic seed-zero behavior; diagnostic noninterference; learner-array permutation invariance for every population arm; exact checkpoint resumption; target-free prediction serving; exclusion of true families/evaluation data from allocation; and exclusion of unseen tasks from dormant-loss aggregation.

Unit tests establish implementation properties on small examples. They do not establish scientific superiority or replace the reporting results.

## Pre-report corrections

1. Initial resume tests exposed Python tuple versus JSON list identity comparison. Checkpoint identities were canonicalized through JSON before comparison. The test log containing the initial failures remains archived; all final resume tests pass.
2. Before reporting, diagnostic aggregation was corrected to count only previously encountered inactive tasks as dormant. Raw per-task changes remain available for every task. The initial profile and development version, its source bytes and metrics are preserved in [pre_report_v0](results/pre_report_v0/). Repeating development after this correction produced **exactly identical training metrics for all 144 runs**, because the correction affects diagnostic summaries, not training or selection. Its 23.84 CPU-seconds are included in the total budget through [corrections.json](results/corrections.json).

No reporting outcomes were used to alter the generator, allocation hyperparameters, success criteria or training code. The offline serving-gap decomposition was added during analysis, is explicitly post-hoc and cannot change a screening decision.

## Integrity and validation

The [read-only verifier](verify.py) checks:

- Current scientific source and archived source bytes against the frozen design lock; selected configurations against the pre-report protocol; the narrative against its pre-report checksum.
- All 8 final profiling, 144 final development and 144 reporting summaries and their available raw-file hashes.
- Exactly 448 parameters, 900 updates and at most 4,000 persistent numeric-state bytes per run.
- All 144 reporting MSEs recomputed from raw traces; scored losses equal the selected learner's pre-update losses; 7,776 evaluation events; paired stream hashes across all six arms.
- The post-hoc serving decomposition independently recalculated from the frozen competence matrices.
- Identical development training metrics before and after the dormant-summary correction.
- All 316 upstream tracked files, all 24 Reviewer 2 framework/results files and 298 prior research-manifest entries unchanged. Only the current research index and delivery manifest advance.

The analyzer additionally validates finite values in all valid numeric fields, normalized affinity rows, diagnostic damage totals and complete architecture/condition/environment/initialization/arm coverage. See [validation.json](results/reporting/validation.json) and [verification_final.json](results/verification_final.json). Unused monolith second-learner rows are intentional padding, not failed numerical outputs.

The repository-wide [delivery manifest](../delivery_manifest.json) fingerprints every delivered research file except itself; caches and bytecode are excluded. Run `python -m research.neural_pilot.verify --delivery` to include that final packaging check. Reading verification results does not require starting experiments.

## Resource accounting and limits

The saved run manifests report measured worker CPU time, wall time, peak worker RSS, numerical-library threads and operation proxies. Logged experiments total **187.94 CPU-seconds**. This includes preflight and both the superseded and final profiling/development work. Reporting itself used **140.11 CPU-seconds** over **80.35 wall-clock seconds** with two workers, each restricted to one numerical thread. Peak observed worker RSS was about **66.9 MiB**. Tests, figure generation, parent-process overhead and publication are not included in these experimental timings.

Saved outputs are exactly hash-verifiable. Fresh floating-point results may depend on NumPy/BLAS/platform versions; cross-platform bitwise identity is not claimed. Three independent reporting environments support exploratory screening, not precise generalization claims. Exact resumption, learner-label invariance and source locks address implementation/provenance questions, not these statistical limits.
