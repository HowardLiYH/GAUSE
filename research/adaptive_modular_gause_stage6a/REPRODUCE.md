# Reproducing Stage 6A without training

Use the publication commit containing this package and the preserved Stage 5C inputs from `ca57925f81a889651db2c3d71b4bc889e4eaf4c6`. Python 3.12, NumPy, SciPy and pytest are needed. Exact versions/platform are recorded in [verification/runtime.json](verification/runtime.json). No GPU, robot data, external dataset or training service is required.

## Verify the published evidence

From the repository root, using the project's environment:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage6a.check_package
```

This read-only command checks final manifest hashes and the prior-file preservation contract. `README.md` is the only intentionally replaced pre-stage file; its original bytes are archived. The manifest excludes itself, the packaging status record, bytecode and local caches. It includes all diagnostic source, raw arrays, reports, locks, logs and the final resource ledger.

For a deeper independent mathematical and aggregation check, use a separate checkout so the published ledger remains unchanged:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage6a.budget .venv/bin/python -m pytest -o addopts= -q research/adaptive_modular_gause_stage6a/tests
.venv/bin/python -m research.adaptive_modular_gause_stage6a.budget .venv/bin/python -m research.adaptive_modular_gause_stage6a.verify
.venv/bin/python -m research.adaptive_modular_gause_stage6a.budget .venv/bin/python -m research.adaptive_modular_gause_stage6a.audit_analysis
```

These commands test pure vector projections and inspect saved artifacts; they do not train or continue a learner. They append their own costs to the copied ledger and may rewrite identical verification outputs, so the copy's final-ledger hash will intentionally differ after running them. Do not overwrite the published ledger to make a hash check pass.

## Reconstruct the same offline diagnostics

In a disposable checkout, first move the copied `results/profile` and `results/offline` directories to an external comparison directory. Preserve them; the diagnostic entry point refuses to overwrite either output directory. Keep all Stage 5C inputs, the published source lock and profile gate. Then run sequentially:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage6a.budget .venv/bin/python -m research.adaptive_modular_gause_stage6a.diagnose profile
.venv/bin/python -m research.adaptive_modular_gause_stage6a.budget .venv/bin/python -m research.adaptive_modular_gause_stage6a.diagnose offline
.venv/bin/python -m research.adaptive_modular_gause_stage6a.budget .venv/bin/python -m research.adaptive_modular_gause_stage6a.analyze
.venv/bin/python -m research.adaptive_modular_gause_stage6a.budget .venv/bin/python -m research.adaptive_modular_gause_stage6a.supplement
.venv/bin/python -m research.adaptive_modular_gause_stage6a.budget .venv/bin/python -m research.adaptive_modular_gause_stage6a.verify
.venv/bin/python -m research.adaptive_modular_gause_stage6a.budget .venv/bin/python -m research.adaptive_modular_gause_stage6a.audit_analysis
.venv/bin/python -m research.adaptive_modular_gause_stage6a.budget .venv/bin/python -m research.adaptive_modular_gause_stage6a.make_tables
```

The initial published gate was deliberately conservative: twice the slowest profiled per-run CPU cost over 96 runs plus a 1200-second reserve and already charged costs. The wrapper enforces one numerical thread, one worker and the remaining 7200 CPU-second ceiling, recording both successful and failed commands. A substantially slower machine should re-evaluate feasibility before the full diagnostic. Do not run this sequence concurrently with another scientific process.

Compare decompressed CSV rows, numeric NPZ arrays and summary values. Gzip/NPZ container metadata, CPU/RSS timings, command timestamps and resource-ledger bytes need not reproduce bit-for-bit. Published artifact hashes establish provenance of the archived package, not bitwise reproducibility of runtime measurements.

`prepare.py` created the original pre-stage preservation/source lock before outcomes. Do not rerun it on the final publication commit and label the resulting file the original lock. `supplement.py` is the explicitly later exploratory magnitude summary; `audit_analysis.py`, `make_tables.py`, documentation and packaging checks were added after the primary diagnostic. Their final versions are covered by the artifact manifest, not misrepresented as pre-analysis-locked code.

## What the procedure can and cannot reproduce

It restores private metadata/weight copies, reconstructs only the minibatch associated with an already-recorded next update, reproduces exact A-GEM sample IDs and actual direction checks, and computes independent probe diagnostics. Missing intermediate weight states remain unavailable. The temporary finite-step expression is never used as a later state. The individual-constraint solver calculates gradient geometry only; there is no GEM learner or trajectory entry point.

The [Stage 6B seeds](configs/stage6b_seed_proposal.json) were selected by identifier exclusion without constructing their environments. The [proposal lock](configs/stage6b_proposal_lock.json) binds version 1 of the prospective contract for review. Neither this reproduction guide nor those seeds authorize Stage 6B training or Stage 7A architecture implementation.
