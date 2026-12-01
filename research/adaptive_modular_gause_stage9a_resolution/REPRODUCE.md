# Reproducing Stage 9A feature resolution and validation

Use the [prior intake reproduction guide](../adaptive_modular_gause_stage9a_continuation/REPRODUCE.md) to obtain the pinned CLEAR archives outside Git. Preserve the split manifests unchanged. The numerical environment is pinned in [parity_environment.json](../adaptive_modular_gause_stage9a_continuation/intake/parity_environment.json). The released encoder, archive hashes, source provenance and licenses are in the [execution package](../adaptive_modular_gause_stage9a_execution/PROVENANCE.md).

This package uses Python 3.11.7, NumPy 1.26.4, PyTorch 2.12.0, torchvision 0.27.0 and Pillow 10.2.0 on the recorded arm64 macOS environment. The historical crop offset is implemented explicitly in `historical_recipe.py`; other pinned decode/resize/normalization operations are unchanged. Frozen model loading is in `frozen_encoder.py`.

From the repository root, each scientific command runs through `budget.py` with one numerical thread and CPU/RSS monitoring. The ledger already contains the actual execution; do not rerun against this published ledger or overwrite evidence. For a fresh reproduction, use an isolated copy, preserve the published ledger read-only, and record the new run's own resource accounting. Never reset the original cumulative budget to resume an interrupted study.

Execution order:

```text
budget.py diagnosis python diagnose_geometry.py
budget.py parity python validate_historical.py original32
budget.py parity python validate_historical.py additional64
budget.py feature_validation python verify_feature_gate.py
budget.py extraction python extract_test.py
budget.py intake python finalize_data.py
```

The additional-sample and recipe freezes must be established in the recorded order; see `verification/additional_sample_freeze.json` and `verification/historical_recipe_freeze.json`. Every per-image tolerance is mandatory. The independent verifier uses saved output and released reference vectors, without rerunning inference. A different decoder/library platform may require a fresh parity assessment; matching dimensions alone is insufficient.

The external cache is the repository parent's `.gause-stage9a-cache`. The `stage9a-resolution` subdirectory holds original32/additional64 extracted vectors, test features and an indexed copy of eligible released train features. Output scripts refuse to overwrite existing feature arrays. Public manifests provide ID-to-row mappings, file hashes and per-vector hashes. No images, feature arrays or checkpoint is published in Git.

The successful historical path leaves the full-regeneration fallback unused. The frozen representation is shared by every approved learner. Verified learner reproduction instructions and source locks follow below; feature parity is not learner-performance evidence.

## Learners, verification and fixed matrices

The verified head implementation uses the same pinned Python/NumPy environment. SciPy and platform versions, all Python source hashes, baseline adapters and the data-gate hash are recorded in [reporting_source_lock.json](verification/reporting_source_lock.json). The source commits for external methods are in [baselines.json](sources/baselines.json); this repository contains independent bounded adapters, not redistributed third-party packages. See [BASELINE_ADAPTERS.md](BASELINE_ADAPTERS.md) for every relevant behavior difference.

In a fresh isolated reproduction with its own ledger/output directory, the order is:

```text
budget.py verification python verify_learners.py
budget.py verification python verify_runner.py
budget.py development python suite.py development
budget.py verification python verify_development.py
budget.py preflight python suite.py preflight
budget.py verification python verify_trajectories.py preflight
budget.py verification python suite.py gate
budget.py reporting python suite.py reporting
budget.py analysis python verify_trajectories.py reporting
budget.py analysis python analyze.py
```

Scripts are addressed from this package or with its full path from the repository root. `suite.py` refuses to overwrite complete or incomplete trajectory evidence. Publishing a passing intake before fitting is a prerequisite recorded in `verification/intake_publication.json`; a fresh reproduction must record its own publication/freeze rather than falsely reusing the original event. The reporting gate is mandatory even if the original host passed it. Reporting uses at most two one-thread CPU workers under the aggregate monitored process limit; no cloud service or GPU is used.

Development uses exactly 204 runs and the stated three-rate grid. Its source lock is preserved separately from the final reporting lock: per-example evaluator serialization was completed after development, without changing learner behavior or chosen rates. Full preflight includes the final evaluator serialization and all twenty ten-bucket snapshots. Its repeated development inputs and artificial identities are engineering fixtures, not validation evidence.

Each trajectory has a compact JSON summary and a gzip JSONL update trace. Full-preflight/reporting runs additionally have a `.predictions.npz` file: `sXX_bYY` arrays are uint8 predicted classes for every complete path and every evaluator example, and `ce_sXX_bYY` arrays are corresponding float32 cross-entropies. These are model outputs, not feature arrays. Reporting row order is the test-feature manifest order restricted to the bucket; engineering row order is specified in `data.py`. Independent verification reconstructs all primary/secondary snapshot counts from these outputs and reconstructs prequential outcomes from the update trace.

Complete model/reservoir checkpoints contain feature records and therefore stay outside Git in the external cache, identified by SHA-256. They can be regenerated from the pinned source and data; continuation is verified on independently deserialized states. Public traces include exact reservoir insertion/retrieval identities, allowing a separate check of prior-buffer membership, repeated accesses and A-GEM's historical routes.

No reporting result may select a learning rate, threshold, preprocessing recipe, architecture or further experiment. The whole matrix is executed once; material verification or resource failure stops for review.

## Verify and interpret the completed results

After the frozen analysis, `verify_statistics.py` independently recomputes all sixteen comparisons, both interval families and 3,840 guards. `describe_allocation.py`, `compare_saved_CF.py` and `summarize_retention.py` are post-reporting, read-only descriptive summaries of the saved evidence, not new experiments or primary tests. The C/F state comparison requires the external saved checkpoints. These scripts do not alter learner parameters, choose new thresholds or feed evaluator outcomes back into training.

```text
budget.py analysis python verify_statistics.py
budget.py analysis python describe_allocation.py
budget.py analysis python compare_saved_CF.py
budget.py analysis python summarize_retention.py
budget.py analysis python finalize_package.py
```

`finalize_package.py` audits all 19,589 prior tracked files, local links, prior ledger continuity, frozen source/data hashes, experiment completeness and resources, then hashes the final package. The ledger and resource summary are excluded from the artifact manifest because the enclosing monitor appends its own charge after the audit exits; final checks and the manifest itself are also excluded to avoid circular hashes. The publication accounting refresh retains this distinction. The frozen scientific source lock remains authoritative for the actual experiment.

The [report](REPORT.md) presents all outcomes, including failed success criteria, unused modules and baseline/data limitations. No reproduction command authorizes another study on the original budget or new architecture development.
