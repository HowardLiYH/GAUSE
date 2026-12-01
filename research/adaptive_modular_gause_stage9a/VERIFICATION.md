# Verification, resources and reproduction of the intake stop

[Static/preservation check result](verification/checks.json) is separate from the [failed data gate](intake/manifest.json). Passing documentation arithmetic and source preservation does not authorize training or imply a passing dataset/implementation/resource gate.

The checker verifies all **19,479 prior tracked files** from `38fb697eeb9521866dd0d9bd3a5b94258f2f4113`. Only the root README changes; its exact previous bytes are archived. It checks the 17/408/204 matrix, sixteen tests, 3,840 guards, linear-head parameter arithmetic, memory/budget constants, equal-class/half aggregation fixtures, ten-context map counts, metadata totals and local links. No historical experiments or model tests are rerun.

The initial range inventory was independently corroborated by downloading the complete 179,932,729-byte test archive, matching its publisher SHA-256, comparing every ZIP member to the range-derived directory and checking every member's CRC. HTTP range offsets and lengths are checked against server responses. Image files were not decoded. The metadata-only training-feature inspection constructs descriptors from a restricted pickle whitelist; it does not materialize numerical tensor vectors or execute upstream code.

The append-only [CPU ledger](results/resource_ledger.jsonl) records the successful availability scan (0.379779 CPU seconds), full-test confirmation (2.056498), metadata-only feature header inspection (0.159897), subsequent static verification and a declared **180-second routine allowance**. Thus intake before static verification charged **182.596174 CPU seconds**, including that allowance. The ledger after each wrapper exits is authoritative; its verification command's own final charge is not included in the check's pre-exit snapshot. No failed scientific command has been omitted. The inspected archives used network wall time, not training CPU; no GPU/cloud service was used.

## Reproduce existing static checks

From the repository root, using Python's standard library:

```sh
python3 research/adaptive_modular_gause_stage9a/verify_intake.py
```

This reads preserved metadata, hashes prior files and writes only the package's `verification/checks.json`; it does not download or train. For a charged local rerun, use the stage budget wrapper. The current checksum manifest pins all intake JSON sources.

## Reproduce the public intake only

The scripts below perform public HTTP metadata/archive reads. They do **not** provide a way around the feature gate. They may create a local cache outside Git. `intake_availability.py` reuses the checked-in dataset revision and licensing snapshot; only a first-ever run without an inventory discovers the publisher head. The initial discovery source is [archived](archive/intake_availability_first_run.py.txt). This subsequent reproduction hardening does not change any observed artifact or require another download.

```sh
python3 research/adaptive_modular_gause_stage9a/budget.py python3 research/adaptive_modular_gause_stage9a/intake_availability.py
python3 research/adaptive_modular_gause_stage9a/budget.py python3 research/adaptive_modular_gause_stage9a/intake_confirm.py
python3 research/adaptive_modular_gause_stage9a/budget.py python3 research/adaptive_modular_gause_stage9a/inspect_feature_header.py
```

For exact-version reproduction, retain the published inventory and revision/URLs; do not delete it to discover a new dataset head. A fresh run adds its own CPU charge; it is not part of the timings above. No full training archive, real model, test feature extraction or reporting outcome is required to verify the missing-feature finding. Raw archives and feature bytes are not committed; manifests retain URLs, sizes and hashes with CLEAR attribution.

## Pending gates

Full training-tensor/encoder/source-group validation, actual source/dependency locks, faithful baseline implementations, gradients, causality, checkpoint continuation, measured learner memory, development-rate selection and the complete seventeen-configuration ten-context preflight are **not performed**. The planned resource formula is not a measured success. The current result is a verified reason to stop, not a completed independent-validation study.
