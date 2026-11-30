# Verification record

The authoritative machine-readable checks are [verification_final.json](results/verification_final.json), [test output](results/tests_final.txt), [analysis validation](results/reporting/analysis_validation.json), and [delivery hashes](DELIVERY_MANIFEST.json).

- 158 tests passed: 136 inherited tests and 22 new tests. The final regression run took 19.30 seconds of wall time.
- 96 reporting trajectories, 5,184 evaluation events reconstructed from stored weights, 86,400 conceptual round decisions/serving histories, and 38,400 preview decisions checked.
- All 24 four-arm branch groups have byte-identical complete starting checkpoints and the same random tapes. All 48 cross-condition pairs have identical first 400 numerical updates; timing fields differ naturally.
- Causal serving uses the prior EMA. Training-batch losses update that EMA; memory-refreshed matching uses a separate matrix. FIFO state is reconstructed solely from already observed assessment batches.
- Gain, sum-positive damage, utility, positive transfer, selected and privileged choices, negative-utility events and copied candidate outcomes are reconstructed from the raw assessment/reference matrices.
- Native/observer gradients, forwards, parameter copies, memory counters, matched observations and committed-update counts reconcile. The full charged worker budget, including both archived attempts, is 509.972296 seconds.
- A separate [statistical audit](results/statistics_verification.json) reconstructed all 320 paired-comparison rows, t intervals, 64-resample sensitivity intervals, and all five comparison decisions from raw run summaries.
- All scientific-source files and archived snapshots match the locked hashes. The final lock predates reporting, and reporting records the successful preflight assessment hash.
- All 3,403 files at the previous commit `a8f4a1d2c38745b6b438d381f21f837fd8c3e2ae` remain byte-identical. Only this new research directory is added.
- Eight scientific figures are supplied as PNG and PDF. PNGs were visually inspected for readable labels, plotting bounds, legends and consistency with the reported values.

The verifier reconstructs saved outcomes and decisions; it does not run a second independent training study. Unit tests compare candidate parameters with literal inherited SGD and compare matching/prefix trajectories with the original implementations. Observer-on/off, resume and identity-permutation tests check isolation. Allocation uses predefined random tapes rather than drawing new randomness during rejected previews.

The independent probes are finite reference estimates, not ground truth expectations. Run/candidate rows are not treated as independent environment replications. Six environments, balanced task families, controlled initial A training, fixed population size and known task labels limit external validity. Matching's balanced assignment is a favorable structural prior for this generator.

Two earlier technical preflight attempts are fully archived. Attempt 01's unused-score NaNs and attempt 02's Boolean JSON serialization did not change the scientific objective or any hyperparameters. Their budget charges and relocks appear in the protocol, logs and final accounting.
