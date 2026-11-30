# Reproduction and artifact verification

## Environment

The recorded environment is Python 3.12.14 on macOS arm64; exact direct dependencies are in [requirements-stage2.txt](requirements-stage2.txt). In a fresh checkout, create a virtual environment and install those packages before the commands below:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r research/adaptive_modular_gause/requirements-stage2.txt
```

## Inspect the delivered evidence without retraining

Run from the repository root with the recorded Python/NumPy/SciPy/Matplotlib/pytest environment. The experiment manifest records Python, NumPy and platform versions; the delivery environment file records all direct analysis/test dependencies.

```sh
.venv/bin/python -m research.adaptive_modular_gause.experiments.verify
.venv/bin/python -m pytest research/adaptive_modular_gause/tests research/neural_pilot/tests research/quality_gate/tests research/assignment_followup/tests -q -o addopts=
```

The verifier checks the scientific lock, all 288 identities and artifacts, model/update/resource counts, common prefixes, replay causality, projection properties, final FIFO contents, recomputed metrics and preservation of all prior tracked files. The root README is the documented exception: its original bytes are checked against the archived copy. Tests run short controlled development simulations; artifact verification does not retrain the reporting runs.

To regenerate tables and figures from saved trajectories:

```sh
.venv/bin/python -m research.adaptive_modular_gause.experiments.analyze
```

These direct commands do not modify the original experiment CPU ledger. The `experiments.validation` wrapper is what the delivered investigation used to record its own verification/analysis/test costs. Regenerating figures may change PDF metadata or rendering bytes across library versions; this does not change the saved neural trajectories.

## Artifact layout

- `configs/historical_files.json`: SHA-256 of the 4,596 preexisting tracked files at the prior commit.
- `configs/seed_audit.json`: prior seed audit and inspected-source list.
- `configs/reporting.json`: metadata-only inspected-seed log, six accepted environments and initialization seeds.
- `configs/protocol_lock.json`, `source_lock.json`, `lock_timestamp.json`: prereport scientific source/configuration hashes and ordering evidence.
- `results/profile` and `results/preflight`: complete development records, CPU projection and source snapshots; no parameter tuning.
- `results/reporting/start_lock.json`: protocol hash and timestamp before reporting dispatch.
- `results/reporting/runs.jsonl`: all 288 run summaries and raw-checkpoint hashes.
- `results/reporting/runs/<run_id>/checkpoint.npz`: full causal trace, final resumable state and all 54 evaluation events, including model parameters at each checkpoint.
- `results/reporting/cells/<cell_id>`: two compatible acquisition-prefix checkpoints and four deterministic random tapes, shared across the cell's 12 arms.
- `results/analysis`: per-environment summaries, full planned comparisons, all individual paired effects and retention guards, interactions, recovery, phase diagnostics and resource tables.
- `results/verification`: exact test logs and artifact-verification record.
- `results/budget_ledger.json`: successful measured costs and conservative reservations for any unknown failed work.
- `figures`: vector PDF and high-resolution PNG exports.
- `DELIVERY_MANIFEST.json`: hashes/sizes of delivered study files, plus the root README hash. The manifest cannot hash itself; Git records its version.

Load a raw checkpoint using the preserved loader:

```python
from research.assignment_followup.core import load_checkpoint
state, trace, events, identity = load_checkpoint(checkpoint_path)
```

The `s_` arrays contain the final learner/memory/history state, `tr_` arrays contain all round records, and metadata contains events and the full run identity. Replay IDs are global training-example IDs `16*t + example_index`, so their chronology can be checked directly. The independent quality and evaluation batches never supply these IDs.

Exact interrupted continuation is supported by `core.engine.simulate` with a matching identity, stream and tape. The production dispatcher intentionally refuses a silently reused partial cell: preserve and charge any failed attempt before arranging an explicit resumed or replacement attempt. This avoids treating unknown partial work as free or mixing source versions.

## Rerun the experiment in a separate checkout

Do not overwrite the delivered results. Create an isolated checkout/worktree at the delivered commit and retain the original package there under a separate archival directory, or use another fresh local clone. In that **reproduction checkout only**, move the existing study `results/` and the three lock files (`protocol_lock.json`, `source_lock.json`, `lock_timestamp.json`) into an archive outside the active study directory. Keep the directive, source, historical archive, configurations and seed audit unchanged. Initialize the new `results/budget_ledger.json` with `{"attempts": []}`. The scientific dispatcher intentionally refuses to rerun a completed phase in place.

Then execute in order:

```sh
.venv/bin/python -m research.adaptive_modular_gause.experiments.validation test
.venv/bin/python -m research.adaptive_modular_gause.experiments.stage2_protection profile
.venv/bin/python -m research.adaptive_modular_gause.experiments.stage2_protection preflight
.venv/bin/python -m research.adaptive_modular_gause.experiments.stage2_protection lock
.venv/bin/python -m research.adaptive_modular_gause.experiments.stage2_protection report
.venv/bin/python -m research.adaptive_modular_gause.experiments.validation verify
.venv/bin/python -m research.adaptive_modular_gause.experiments.validation analyze
```

The runner sets one numerical-library thread per worker and dispatches at most two workers. A new machine must pass its own budget profile. Deterministic equality is tested within the recorded numerical environment; floating-point BLAS/platform differences can require numerical rather than byte equality of computed values. File-hash verification always refers to the specific delivered files, not to every independently regenerated compression/PDF byte.

## Scope

The reporting experiment uses generated labeled regression tasks and a controlled A prefix. It is not a public real-data, task-free, world-model or control benchmark. Its reproduction does not rerun every historical experiment elsewhere in the repository. No Stage 3 or other new mechanism is part of these commands.
