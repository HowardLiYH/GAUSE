# Reproduction and inspection

Run from the repository root with Python 3.12 and NumPy 2.3.5; pytest 9.2.0 and matplotlib 3.11.2 were used for tests/figures. No GPU is required. Exact platform and sources are in [source_lock.json](configs/source_lock.json). The package reuses unchanged repository neural/matching/A-GEM numerical functions, so retain the whole checkout.

The scientific commands below are explicit actions, not scripts automatically executed by opening this report. Each uses the resource wrapper, one numerical-library thread and one worker. The resource ledger is append-only, includes failures, and imposes the shared 7,200 CPU-second limit. On a fresh reproduction, preserve the delivered ledger as provenance before setting up a separately budgeted study; do not silently delete prior charges or raw results.

Inspect or verify the delivered package without running new full trajectories:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage5a.budget .venv/bin/python -m research.adaptive_modular_gause_stage5a.verify
```

This independently recomputes stored losses/provenance and performs 24 ten-step checkpoint continuations plus a tiny evaluator-isolation fixture. It does not rerun the development study. `checkpoints.load(path, index, initialization, rule)` restores disk snapshots, including scalar manager fields and consumed audit state. Indices 0–119 correspond to 10–1200 completed updates.

Run the contract tests:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage5a.budget .venv/bin/python -m pytest -o addopts= -q research/adaptive_modular_gause_stage5a/tests
```

Rebuild descriptive tables and figures from existing results:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage5a.budget .venv/bin/python -m research.adaptive_modular_gause_stage5a.analyze_report
.venv/bin/python -m research.adaptive_modular_gause_stage5a.budget .venv/bin/python -m research.adaptive_modular_gause_stage5a.supplement
```

Use `analyze_report`, not the preserved first-attempt `analyze` module; see the [correction record](VERIFICATION.md). These rebuild derived outputs, not model trajectories.

For a separately requested full reproduction, write to a fresh directory and compare numerical results to all 24 delivered runs:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage5a.budget .venv/bin/python -m research.adaptive_modular_gause_stage5a.reproduce --output-name reproduction_check
```

This entry point was provided but **not executed** as an extra study during Stage 5A. It checks arrays and JSON content, excluding compression timestamps and performance measurements. It refuses existing output directories. The original `runner development` is the one-time acquisition entry point; do not invoke it over delivered results or overwrite the original start lock. Likewise, do not rerun `prepare`/`profile_lock` over the published provenance files.

## Raw file contract

Each `results/development/eENV_iINIT_RULE/` contains:

- `trace.jsonl.gz`: every update, pre-target server, recipient, training/scoring losses, parent/version pointers, replay IDs and projection statistics.
- `assessments.jsonl.gz`: 120 checks × five versions × two experts, containing all four estimates, all three thresholds, statuses, evidence/model ages, audit identity and independent reference loss/SE.
- `cached_ledger.jsonl.gz`: midpoint staleness diagnostics, separate from primary comparisons.
- `checkpoints.npz`: 120 complete parameter/packed-evidence/common-engine snapshots, including audit consumption state.
- `boundaries.json`: before/after every visit, with all version losses, causal servers and unknown-context evaluator diagnostics.
- `summary.json`: identity, counters, resource measurements and file hashes.

The seed audit selects six fresh environment seeds and two fresh initialization seeds before outcomes, conservatively excluding prior tracked numeric literals and structured seed records. It uses a separate profile environment/initialization. Coefficients, schedule, thresholds, freshness rules and memory split are fixed in [protocol.json](configs/protocol.json) and [SPECIFICATION.md](SPECIFICATION.md).

[Primary environment tables](results/analysis/estimators_by_environment.csv), [full confusion tables](results/analysis/confusion.csv), [pooled confusion](results/analysis/confusion_pooled.csv), [age/capability/expert strata](results/analysis/strata.csv), [uncertainty](results/analysis/uncertainty.csv), [audit waits](results/analysis/audit_refresh_waits.csv), [version retention](results/analysis/version_retention.csv) and the final manifest make the conclusions traceable without training anything.
