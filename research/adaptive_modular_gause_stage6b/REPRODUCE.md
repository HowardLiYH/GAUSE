# Stage 6B reproduction

Use the publication commit containing this package. Its parent research state is `4b174dc853b9eda87db2cd35962ee6fc85e6df62`. Exact Python/library/platform versions, source hashes and approved seeds are in [runtime metadata](verification/runtime.json), [source lock](configs/source_lock.json) and [protocol configuration](configs/protocol.json). All training is local CPU NumPy; no GPU, external dataset or robot is required.

## Verify archived artifacts

From the repository root:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage6b.check_package
```

This checks the final manifest, the approved proposal/source locks, documentation links and preservation of pre-stage files. The previous root README is archived exactly. The manifest excludes itself, its status record and local caches; it includes raw outputs, diagnostics, analysis, reports, logs and the resource ledger.

For independent endpoint/statistical/numerical verification in a separate checkout:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage6b.budget .venv/bin/python -m research.adaptive_modular_gause_stage6b.verify
```

This reads raw records, recomputes all twenty endpoints and the ten-test Holm family, checks geometry/versioning and reproduces six 100-update checkpoint continuations from archived reporting states. Those continuations verify determinism; they are not new independent reporting trajectories. The wrapper records their CPU cost. Work in a copy because the copied resource ledger and verification outputs will be updated, intentionally changing the ledger hash.

## Reproduce the approved experiment

The original 144-trajectory run is complete and closed. A reproduction is a new invocation of the same frozen contract, not permission to tune or add experimental variants. In a disposable checkout, preserve the published outputs outside the new output locations before rerunning; the runner refuses to overwrite existing raw runs or an existing reporting-start marker.

Run sequentially, using only the already-observed development seed pair for preflight:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage6b.budget .venv/bin/python -m pytest -o addopts= -q research/adaptive_modular_gause_stage6b/tests research/adaptive_modular_gause_stage6a/tests
.venv/bin/python -m research.adaptive_modular_gause_stage6b.budget .venv/bin/python -m research.adaptive_modular_gause_stage6b.runner preflight
.venv/bin/python -m research.adaptive_modular_gause_stage6b.budget .venv/bin/python -m research.adaptive_modular_gause_stage6b.preflight
```

The archived source lock includes the **original** preflight gate. Keep that gate alongside the lock for provenance; a reproduced runtime gate may differ in timings and therefore hashes. Before reporting, verify that the newly measured gate passes, archive its measurements, and restore the original gate file to the source-locked location. Do not alter source hashes to disguise scientific changes. The source lock was created before reporting by `lock.py`; rerunning that original-provenance command on a later commit is deliberately rejected.

After successful parity, numerical and budget checks, reproduce the same fixed reporting factorial and analysis:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage6b.budget .venv/bin/python -m research.adaptive_modular_gause_stage6b.runner reporting
.venv/bin/python -m research.adaptive_modular_gause_stage6b.budget .venv/bin/python -m research.adaptive_modular_gause_stage6b.analyze
.venv/bin/python -m research.adaptive_modular_gause_stage6b.budget .venv/bin/python -m research.adaptive_modular_gause_stage6b.verify
.venv/bin/python -m research.adaptive_modular_gause_stage6b.budget .venv/bin/python -m research.adaptive_modular_gause_stage6b.post_analysis_details
.venv/bin/python -m research.adaptive_modular_gause_stage6b.budget .venv/bin/python -m research.adaptive_modular_gause_stage6b.make_report
```

Retain failed commands and charges. The wrapper sets one numerical thread, uses one worker, and enforces the remaining 7200 CPU-second ceiling. Do not run other scientific jobs concurrently. A slower machine must pass its own conservative full-run projection, including analysis/verification reserve, before reporting.

Compare decompressed JSON/CSV records, NumPy arrays, endpoint values, tests and decisions. Gzip/NPZ metadata, execution timestamps, CPU/RSS and resource ledgers need not match byte-for-byte. Published hashes establish the exact archive; they do not promise identical runtime metadata on another machine.

## What is held fixed

The approved proposal remains preserved under Stage 6A and in [the exact archive](archive/APPROVED_PROTOCOL_V1.md). The [execution contract](PROTOCOL.md) fixes the additional observer grid and accounting before fresh reporting. The new learner compiles an isolated binding of the historical step, preserving all non-projection behavior; no historical algorithm is edited. SGD and A-GEM are validated against their old complete preflight traces. GEM uses the unchanged Stage 6A homogeneous solver.

The scientific source and primary statistical analysis were locked before reporting. `post_analysis_details.py` was added after primary results for explicitly exploratory disclosure of already-recorded finite-step magnitudes and an independent check of focal descriptive rates; it generates no new gradients or training. `make_report.py`, narrative documents, figures and publication helpers were added afterward for presentation/packaging. These later files are covered by the final artifact manifest. Initial test failures and their corrections are preserved in `archive/preflight_fix1` and `results/tests_attempt1.log`; they occurred before any reporting trajectory.

The archived observer runs at update indices 9,19,...1199 and records actual pre/post losses. It does not give evaluator observations to learning. Its grid differs from Stage 6A's read-only next-update grid. Use each study's stated denominators, and do not treat checkpoints as independent trials or replay IDs as pathwise identical after algorithms diverge.

Stage 6B is the final standalone protection experiment. Reproduction instructions do not authorize further mechanism sweeps or Stage 7A implementation. The next architecture protocol must receive separate review and approval.
