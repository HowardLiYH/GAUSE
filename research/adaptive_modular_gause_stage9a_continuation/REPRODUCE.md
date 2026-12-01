# Reproducing the split amendment and saved parity failure

The published outcome is **amended image-level intake passes; numerical feature parity fails**. No test extraction or training command is provided. The instructions below document the actual run for reproducibility; they do not authorize the agent to repeat or modify the stopped experiment.

Use the already pinned archives in the sibling `.gause-stage9a-cache` directory outside Git. [Prior provenance and download hashes](../adaptive_modular_gause_stage9a_execution/PROVENANCE.md) identify the exact release, encoder and original training features. Use Python 3.11.7, NumPy 1.26.4, PyTorch 2.12.0, torchvision 0.27.0, Pillow 10.2.0 and psutil 5.9.0; the full original CPU build/transform source record is in [parity_environment.json](intake/parity_environment.json). No new packages were installed.

From the repository root, the executed sequence was:

```sh
PYTHON=/opt/anaconda3/bin/python3
PKG=research/adaptive_modular_gause_stage9a_continuation
"$PYTHON" "$PKG/budget.py" intake "$PYTHON" "$PKG/derive_intake.py"
"$PYTHON" "$PKG/budget.py" verification "$PYTHON" "$PKG/verify_intake.py"
# The published parity_source_lock.json was frozen here, before inference.
"$PYTHON" "$PKG/budget.py" parity "$PYTHON" "$PKG/parity.py"
# Expected exit 2: save all 32 discrepancies, stop numerical execution.
"$PYTHON" "$PKG/budget.py" parity "$PYTHON" "$PKG/finalize_parity_gate.py"
# Expected exit 2: numerical failure remains decisive despite the CPU gate passing.
"$PYTHON" "$PKG/budget.py" verification "$PYTHON" "$PKG/verify_parity_result.py"
```

`derive_intake.py` only reads the source archives and writes derived manifests. `verify_intake.py` independently rereads image contents and source metadata and verifies the exclusions, hash splits, test categories and parity selection without importing the derivation implementation. No raw photographer identity is published or passed to a learner.

`parity.py` accepts only frozen development images, verifies manifest hashes and the unchanged numerical environment, strictly loads the released CPU encoder and executes the one prescribed 32-image run. Both tolerances are evaluated separately per image. Every result is written even if an early image fails. The [frozen protocol](PARITY_PROTOCOL.md) specifies exactly what the throughput measurement includes.

`finalize_parity_gate.py` uses the already charged run and saved timings. `verify_parity_result.py` does not import Torch or rerun inference: it verifies source/sample locks, pass/fail arithmetic, timing/resource arithmetic and ledger continuity, and creates the complete error CSV. `verify_package.py` checks final preservation and publication consistency.

The cumulative ledger begins with the **verbatim** earlier ledger. Do not zero it or count its carry-forward amounts twice. Reproductions should use an isolated copy while preserving published records; commands append charges and overwrite their generated output files. The process monitor needs host process-statistics access on macOS. It enforces one numerical thread, the remaining CPU allowance and 2 GiB RSS, and kills the child if monitoring becomes unavailable. Run one launcher at a time.

Do not interpret an exit-0 verifier as feature parity passing. Its output explicitly verifies the saved **failure**. There has been one feature-forward experiment, on 32 development images; there are no generated test features, fitted heads, reporting results or validated baseline implementations in this continuation package.
