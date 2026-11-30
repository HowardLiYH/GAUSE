# Reproducing Stage 3

The repository includes the complete measured run, not just summary plots. Use the exact published commit in [PUBLICATION.md](PUBLICATION.md). Run commands from the repository root. Python 3.12.14, NumPy 2.3.5, SciPy 1.18.1, Matplotlib 3.11.2, and pytest 9.2.0 were used on a local macOS CPU. No GPU, real robot, external data, or cloud service is needed.

## Verify the saved study without new training

Create an environment from `research/adaptive_modular_gause_stage3/requirements.txt`, then:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/gause-stage3-mpl
export XDG_CACHE_HOME=/private/tmp/gause-stage3-cache
python -m research.adaptive_modular_gause_stage3.delivery.make_manifest --check
python -m research.adaptive_modular_gause_stage3.verify
```

The verifier checks source/protocol locks, hashes of raw checkpoints and random tapes, all 480 configurations, shared acquisition, finite traces, FIFO chronology/content, parameter/update budgets, quality gates at selection, held identities, A-GEM constraints, recomputed metrics, and all prior tracked files. The intentionally replaced root README is checked against its exact archive. Verification writes its own status record; run on a disposable checkout if you want the published tree to remain byte-identical. Check the delivery manifest **before** regenerating any artifacts whose hashes it records.

To check implementation behavior (this performs small test trajectories):

```sh
python -m pytest research/adaptive_modular_gause_stage3/tests research/adaptive_modular_gause/tests research/neural_pilot/tests research/quality_gate/tests research/assignment_followup/tests -q -o addopts=
```

## Recompute tables and figures from saved data

```sh
python -m research.adaptive_modular_gause_stage3.delivery.analyze_with_plot_fix
python -m research.adaptive_modular_gause_stage3.offline
python -m research.adaptive_modular_gause_stage3.delivery.audit_saved_results
```

These commands perform no new learning. `offline` reads the original Stage 2 checkpoints and regenerates only independent probe reference distributions. The delivery audit is a post-report arithmetic/diagnostic aggregation, not a new hypothesis family or mechanism. PDF metadata, CPU counters and generated verification timestamps can differ on reproduction; numerical tables and predictions are the scientific comparison targets.

The locked `analyze.py` has a one-dimensional subplot legend indexing error in figure 6. The delivery wrapper corrects only that plotting expression in memory, leaving the locked source and all statistical functions unchanged. The first failed analysis, its tables, partial figures, log, and CPU charge are preserved in `results/analysis_attempt_001_partial/` and the budget ledger. Use the corrected entry point above rather than the raw locked module.

## Repeat the complete experiment in a disposable checkout

Keep the published checkout intact. In a separate clone at the published commit, preserve the original package, then clear only the new Stage 3 generated directories and three generated locks as follows:

```sh
python - <<'PY'
from pathlib import Path
import json, shutil
p=Path('research/adaptive_modular_gause_stage3')
for name in ('results','figures'):
    shutil.rmtree(p/name)
for name in ('protocol_lock.json','source_lock.json','lock_timestamp.json'):
    (p/'configs'/name).unlink()
(p/'results').mkdir()
(p/'results/budget_ledger.json').write_text(json.dumps({'ceiling_cpu_seconds':7200.,'attempts':[]}))
PY
python -m research.adaptive_modular_gause_stage3.validation test
python -m research.adaptive_modular_gause_stage3.study profile
python -m research.adaptive_modular_gause_stage3.study preflight
python -m research.adaptive_modular_gause_stage3.study lock
python -m research.adaptive_modular_gause_stage3.study report
python -m research.adaptive_modular_gause_stage3.validation verify
python -m research.adaptive_modular_gause_stage3.delivery.analyze_with_plot_fix
python -m research.adaptive_modular_gause_stage3.validation offline
python -m research.adaptive_modular_gause_stage3.delivery.audit_saved_results
```

Do not clear or alter any historical or Stage 2 files. The scientific source/configuration hash should remain identical, but timing-dependent locks/run identities will record the new execution. Completed phases deliberately reject silent overwrite or uncharged reruns. Preserve and inspect a failed attempt before correcting it; do not delete failures to obtain favorable evidence. At most two workers run, with one numerical thread each. The runner reserves CPU before dispatch and enforces per-cell CPU bounds.

## Artifact map

- `USER_STAGE3_DIRECTIVE.md`: exact user authorization and boundaries.
- `DESIGN_REVIEW.md`, `MATHEMATICS.md`, `PROTOCOL.md`: prospective design and interpretation.
- `configs/`: prior-file and seed audits, metadata selection, protocol/source locks.
- `results/profile/`, `results/preflight/`: all development outcomes and source snapshots.
- `results/reporting/`: 480 full checkpoints, per-run summaries, 48 shared-prefix/tape cells, and execution manifest.
- `results/analysis/`: environment means, all paired effects, uncertainty/multiplicity, retention guards, recovery, stability, resources, and diagnostic aggregations.
- `results/offline_stage2/`: read-only secondary analysis of all 288 Stage 2 trajectories.
- `results/verification/`: test outputs, artifact verification, independent arithmetic audit.
- `results/budget_ledger.json`: measured work and all retained failed/reserved attempts.
- `figures/`: eight PNG/PDF figure pairs.
- `DELIVERY_MANIFEST.json`: SHA256 for all delivered Stage 3 files and the current root README, excluding itself and caches.

The shared first 100 A updates are physically computed once per cell and copied into ten arms. There are 432,000 conceptual reporting commits and 388,800 unique computed commits. This is the prespecified controlled-acquisition design, not 480 fully independent samples; the inference unit is the twelve environments.
