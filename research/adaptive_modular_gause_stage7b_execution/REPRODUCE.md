# Reproduction and provenance

This package is the separately approved execution of [Stage 7B v1](../adaptive_modular_gause_stage7b/PROTOCOL.md), based on proposal commit `ff0f28c7c6dc3fa9aec15d9e04a06182a902af79`. It preserves the [approval](USER_APPROVAL.md), [source lock](configs/source_lock.json), [passed gate](verification/preflight.json), raw development/reporting records, tests and CPU ledger. Published historical files must not be overwritten.

## Read-only verification of the published package

From the repository root, use Python 3.12 with NumPy 2.3.5, SciPy 1.18.1 and Matplotlib 3.11.2 (the measured runtime is in [preflight extras](verification/preflight_extras.json)). No GPU, cloud service, robot or external dataset is used. Set numerical thread limits to one. `threadpoolctl` is optional runtime introspection.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m unittest discover -s research/adaptive_modular_gause_stage7b_execution/tests -t . -v
python -c 'from research.adaptive_modular_gause_stage7b_execution.common import check_lock; check_lock()'
```

The [raw verifier](verify.py) independently reconstructs twenty endpoints, paired environment effects, Holm adjustment, all guards, every saved update's projection/mask, all checkpoint replay metadata and representative G function/gradient/hybrid diagnostics. It evaluates saved states without retraining. It writes `verification/final_checks.json`; run it in a disposable copy if preserving published bytes:

```sh
python -m research.adaptive_modular_gause_stage7b_execution.verify
```

## Full reproduction in a separate disposable checkout

Full retraining is a new invocation by the reproducer, not an automatic continuation of this completed study. Use an isolated checkout and preserve its original outputs under `reference_*` names. The runner refuses to overwrite a trajectory or start reporting twice. Move `results`, `analysis` and `figures` aside; copy `verification` aside before overwriting checks. Recreate `results` and initialize its ledger with an exact copy of `research/adaptive_modular_gause_stage7b/results/resource_ledger.jsonl` so the original 193.953552 CPU seconds remain charged. Never reset the published ledger in the main checkout.

Use the repository Python environment below (or substitute its interpreter). Every scientific command, including failed attempts, goes through the CPU wrapper:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage7b_execution.budget .venv/bin/python -m unittest discover -s research/adaptive_modular_gause_stage7b_execution/tests -t . -v
.venv/bin/python -m research.adaptive_modular_gause_stage7b_execution.budget .venv/bin/python -m research.adaptive_modular_gause_stage7b_execution.runner preflight
.venv/bin/python -m research.adaptive_modular_gause_stage7b_execution.budget .venv/bin/python -m research.adaptive_modular_gause_stage7b_execution.preflight checks
.venv/bin/python -m research.adaptive_modular_gause_stage7b_execution.budget .venv/bin/python -m research.adaptive_modular_gause_stage7b_execution.verify --preflight
```

Capture the passing unittest output as `verification/tests_final.log`. The preserved `preflight_source_lock.json` must still match. Run `preflight gate`, inspect its result, then run `lock` to freeze the new machine's measured checks before `runner reporting`. **Do not run reporting on a failed gate or reduce any arm, probe or diagnostic to fit.** The gate uses the slowest complete preflight, twice 384 trajectories and a 1,200-second analysis reserve under the same 7,200-second ceiling.

After complete reporting, run `analyze`, `verify` and `figures` through the same `budget` wrapper. A writable `MPLCONFIGDIR` avoids repeated Matplotlib font-cache construction; its construction cost is still charged when incurred. Run each phase once and preserve all failures. Reporting uses environments 2523001–2523012 and initializations 2529001/2529002 in fixed order; development checks use 51001/51008 only.

## Artifact interpretation

Each trajectory contains pre-feedback trace, recovery probes, assessments/audit consumption, module removals, sampled and independent protection diagnostics, checkpoints, pre-visit states, raw gradient geometry and a summary with file hashes. G additionally records every serving pair/probability, weighted and unweighted path losses, routing work and stability diagnostics.

The statistical unit is an independent environment, after averaging its two initializations. There are eight primary tests and 1,920 guards, not 384 independent statistical replicates. G/H compares the complete routing/allocation package, including cold start and replay exposure. No target-informed oracle is served. See [implementation](IMPLEMENTATION.md), [report](REPORT.md), [resources](RESOURCES.md) and [recommendation](RECOMMENDATION.md).

Two early unittest-discovery command errors are preserved in `tests_attempt_02.log` and `tests_attempt_03.log`; they occurred before preflight and did not change a method or seed. The corrected import/discovery setup passed. All preflight and reporting attempts remain in the ledger and logs.
