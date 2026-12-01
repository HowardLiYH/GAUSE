# Reproduce the amended intake stop

These instructions reproduce the intake audit and its failure; they do **not** run parity, generate test features or train models. Run from the GAUSE repository root. Paths below are repository-relative command arguments.

Use the exact environment in [numerical_environment.json](intake/numerical_environment.json), plus psutil 5.9.0 for the resource monitor. The published run used `/opt/anaconda3/bin/python3`; set the `PYTHON` command below to the matching interpreter on another machine. CPU-only device selection is explicit. No loader workers or subprocess workers are created by the audited child scripts.

```sh
PYTHON=/opt/anaconda3/bin/python3
PKG=research/adaptive_modular_gause_stage9a_execution
"$PYTHON" "$PKG/budget.py" intake "$PYTHON" "$PKG/download_train.py"
"$PYTHON" "$PKG/budget.py" intake "$PYTHON" "$PKG/audit_data.py"
```

The scripts use a sibling `.gause-stage9a-cache` directory **outside the Git repository**. Place the exact official test ZIP there as `clear10-test.zip`; its pinned URL and expected hash are in the [previous intake](../adaptive_modular_gause_stage9a/REPORT.md). The training downloader verifies the complete published SHA-256 before renaming its partial download. Both full archives are rehashed independently by the verification command below.

`audit_data.py` intentionally exits **2** after writing `intake/gate_status.json` with `STOP_FOR_REVIEW`. It checks all ZIP CRCs, metadata membership, training feature tensors, checkpoint compatibility, image-byte hashes and available source groups. It never performs a model forward pass. Do not interpret exit 2 as an invitation to repair membership or continue to extraction.

```sh
"$PYTHON" "$PKG/budget.py" verification "$PYTHON" "$PKG/verify_stop.py"
```

The independent verifier should exit 0, reproduce both archive hashes, find exactly one shared image-content hash, directly compare the duplicate bytes and reproduce 1,713 shared photographer groups with 13,427 training and 3,602 approved test images. It does not import the primary audit. Its successful return verifies the **failure finding**.

The monitor must be able to read child process statistics. The published run needed host process-monitoring access because the app sandbox blocked macOS process enumeration. The corrected wrapper kills its child and records failure if monitoring becomes unavailable. Its CPU limits reserve 3,600 seconds for analysis; parity/extraction and development have separate sub-caps. It enforces 2 GiB sampled aggregate RSS, checks the final OS peak, and records child plus monitor CPU. Use one launcher at a time. Review any monitoring failure before proceeding.

Reproduction appends new charges and rewrites generated audit outputs. Preserve the published checkout and ledger when making a separate reproduction; do not present rerun timing as the original measurement. The [ledger](results/resource_ledger.jsonl) includes failed commands. The [first path-checker source](sources/audit_data_before_path_fix.py.txt) is retained only to explain the charged `.jpg`-assumption failure, not as the corrected audit.

The 32-image parity rule, tolerances and conservative extraction gate are still those in the [approved amendment](../adaptive_modular_gause_stage9a/FEATURE_AVAILABILITY_AMENDMENT.md) and [latest approval](USER_APPROVAL.md). They were **not reached**, and no complete extraction runner or learner implementation is represented as verified here.
