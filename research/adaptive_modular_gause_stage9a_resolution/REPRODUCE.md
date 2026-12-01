# Reproducing the feature resolution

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

The successful historical path leaves the full-regeneration fallback unused. The frozen representation is shared by every approved learner. Learner reproduction instructions and source locks will be added with verified implementation; feature parity is not learner-performance evidence.
