# Verification and offline reproduction

This package reads saved Stage 2/3 models. **Do not run historical training scripts or their training-based test suites to reproduce Stage 4A.** No Stage 4B entry point exists. Run commands from the repository root with the existing environment or compatible Python 3.12, NumPy 2.3, Matplotlib 3.11 and pytest 9.2. Exact local versions: Python 3.12.14, NumPy 2.3.5, Matplotlib 3.11.2, pytest 9.2.0. No GPU dependency is required.

## Check the delivered package

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage4a.delivery --check
```

This checks the delivered file hashes, historical preservation and local documentation links without changing the CPU ledger or saved outputs. The retained interactive allowance covers small delivery checks. The prior-file manifest covers 7,053 files from `5e44e0cdca8c05fa0668b2599c76796ad0a8b6e6`; only the root README is intentionally revised, and its original bytes are archived.

The original eleven-test output is [preserved](results/tests_attempt_001.txt). The tests verify adequacy categories, causal memory boundaries, gradient geometry, saved-gradient reconstruction, no parameter mutation and absence of training entry points. To repeat just these offline tests in a disposable reproduction checkout:

```sh
.venv/bin/python -m pytest -q research/adaptive_modular_gause_stage4a/tests
```

If repeating under the research CPU ceiling, account for the pytest child process CPU in the reproduction ledger, as done in the delivered ledger. The historical 121-test Stage 3 claim is not a claim that those tests were rerun during Stage 4A.

## Recompute offline results in a disposable checkout

Use a separate clone of the delivered commit so the published outputs stay intact. The full repository is needed because the 696 checkpoint files are inputs. Do not copy only this directory. The scan intentionally refuses to overwrite an existing output directory.

In the disposable clone, preserve the published results and figures before recomputing:

```python
from pathlib import Path
import json
p = Path('research/adaptive_modular_gause_stage4a')
archive = p / 'reproduction_original'
archive.mkdir()  # deliberately fails rather than overwrite an earlier attempt
(p / 'results').rename(archive / 'results')
(p / 'figures').rename(archive / 'figures')
(p / 'results').mkdir()
(p / 'results/budget_ledger.json').write_text(json.dumps({
    'ceiling_cpu_seconds': 7200, 'attempts': []
}, indent=2) + '\n')
```

Then run sequentially:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage4a.scan stage2
.venv/bin/python -m research.adaptive_modular_gause_stage4a.scan stage3
.venv/bin/python -m research.adaptive_modular_gause_stage4a.summarize
.venv/bin/python -m research.adaptive_modular_gause_stage4a.verify
.venv/bin/python -m research.adaptive_modular_gause_stage4a.write_findings
```

Every command above is offline and charges process CPU. The fixed source lock must match before interpreting results. A one-saved-run preflight is available as `scan stage2 --limit 1` or `scan stage3 --limit 1`; it creates separate outputs and performs no training. Normal full scans include both matching and historical context arms, but geometric/verification diagnostics focus on matching SGD/A-GEM. Do not invoke simulate, step or any training runner.

Compare uncompressed CSV content and JSON scientific values with `reproduction_original/results`. Gzip headers, plot metadata, CPU timings and wall times may differ. `summarize` writes deterministic scientific counts; `verify` independently checks main aggregate counts, stored hashes and first/final evaluator matrices from weights for every run. `write_findings` writes four evidence documents from those tables; other mathematical/protocol documents are manually reviewed research artifacts. Leave the original delivery manifest unchanged in the disposable clone; it will intentionally cease to match recomputed timestamps/ledger/figures.

## Provenance and interpretation

- `configs/analysis_lock.json` locks the scan/geometry/common scientific code, inherited dependencies, plan, tests and directive **after saved-state preflight and before the full scans**.
- `results/stage2/input_hashes.json` and `results/stage3/input_hashes.json` bind every input checkpoint to the original run manifest.
- `results/verification.json` preserves independent consistency checks and the exact legacy similarity reconstruction.
- `results/budget_ledger.json` preserves CPU, preflights, tests and the failed findings-rendering attempt. The zero-category renderer correction did not change the locked scientific calculations.
- `DELIVERY.json` seals all deliverable files and the root README, excluding itself and runtime caches. It also records final historical preservation and link checks.

The scanner uses a unique EMA winner for reliable retrieval. The independent audit verifies no ties across all 110,316 known-capability records, so this is equivalent to actual retrieval in the delivered corpus. For a different corpus with ties, distinguish unique recipient retrieval from all-tied-experts-adequate capability retrieval before interpreting that field.

All reports distinguish current-version inactive tasks from old-A retention after drift. Repeated buffer queries, sampled episode spans, counterfactual first-order relief and finite evaluator losses are diagnostics, not independent replicates, new trajectories or population-level guarantees.
