# Reproducing Stage 5C

Use the published repository commit, Python and package versions in [software.json](configs/software.json). This is CPU-only NumPy code. No GPU, robot, real-data download or cloud service is required. One numerical-library thread and one sequential worker were used. Set `MPLCONFIGDIR` to a writable temporary directory if the default Matplotlib cache is unavailable.

The complete artifacts are under [results/reporting](results/reporting), [analysis](analysis), [figures](figures), and [verification](verification). The user directive is preserved verbatim. The protocol, implementation, seeds, analysis and inherited Python sources were locked locally before reporting, with hashes in [source_lock.json](configs/source_lock.json) and a start record in [reporting_start.json](results/reporting_start.json). This is a timestamped repository workflow, not an externally registered preregistration.

The final mathematical review corrected an unused analytical helper and the explanation of mixed ties; [TIE_CORRECTION.md](TIE_CORRECTION.md) records exact original snapshots and the explicit source-lock amendment. The active enumerator and all reporting/analysis sources were unchanged. `verification/extra_audit.py` and `make_report.py` were added after the prospective lock for independent validation and presentation only.

## Audit the published package without retraining

From the repository root, using the corresponding virtual environment:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv/bin/python -m pytest -o addopts= -q research/adaptive_modular_gause_stage5c/tests
```

The 14 tests include small previously observed-seed training fixtures. The stronger artifact audit additionally replays twelve 100-step checkpoint continuations; it is therefore bounded verification, not purely static inspection:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage5c.budget .venv/bin/python -m research.adaptive_modular_gause_stage5c.verify
```

This checks all raw-file hashes, all 432 loss means, feasible maps, causal memory/protection contracts, versioned states, paired statistics, retention guards, source locks and preservation of the 7,437 pre-stage files. Only the root README differs; its exact prior bytes are archived. The resource wrapper appends a new local ledger row. Published summary CPU timing cannot be reproduced exactly across machines.

## Recreate a single trajectory in a new output directory

Do not overwrite published results. `runner.run` refuses an existing destination. For example, in a disposable checkout:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage5c.budget .venv/bin/python -c "from research.adaptive_modular_gause_stage5c.runner import run; run('calibration',71001,81001,'versioned','nonempty','agem','reproduction')"
```

Use `original`, a selected original seed, and `unchanged` or `changed` for the other family. Compare decoded NPZ arrays and JSON/JSONL content, not gzip bytes: compressed-file timestamps and measured CPU/wall/RSS fields differ. Parameter, ownership, serving, replay and evidence trajectories should match exactly in the recorded numerical environment.

## Full rerun

Use a fresh disposable checkout. Preserve `configs`, `verification/preflight.json` and all inherited sources. Move the published **Stage 5C results directory only** outside that checkout, create a new empty Stage 5C results directory, and initialize its `resource_ledger.jsonl` with a 120 CPU-second routine-work allowance. Keep the historical package elsewhere for comparison. Do not call `prepare` again on a post-stage checkout: its audit was intentionally against the pre-stage commit and would now encounter the new seeds in tracked artifacts.

Run the same bounded preflight on the previously observed seeds before a full rerun:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage5c.budget .venv/bin/python -m research.adaptive_modular_gause_stage5c.runner preflight
```

Check the resulting per-run CPU costs. Twice `288 × max(original CPU) + 144 × max(calibration CPU)`, plus already charged CPU and a 1,200-second verification/analysis reserve, must fit 7,200 CPU-seconds. The published full-parity gate remains preserved rather than overwriting a source-locked record with new timings. On slower hardware stop if this projection fails; do not shorten visits or reduce seeds and call it the same study.

Then run:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage5c.budget .venv/bin/python -m research.adaptive_modular_gause_stage5c.runner reporting
.venv/bin/python -m research.adaptive_modular_gause_stage5c.budget .venv/bin/python -m research.adaptive_modular_gause_stage5c.analyze
.venv/bin/python -m research.adaptive_modular_gause_stage5c.budget .venv/bin/python -m research.adaptive_modular_gause_stage5c.verify
```

The top-level `original_environments`, `calibration_environments` and `initializations` in [protocol.json](configs/protocol.json) define this stage. The nested `calibration` object is the exact prior configuration, including its historical seed metadata; those old reporting seeds are not used by this runner.

## Artifact map and interpretation

- Original runs: complete final checkpoint/trace/event arrays, nine visit-end states, common probe curves and summary/resource counters.
- Calibration runs: all 1,200 causal step records, 120 complete packed checkpoints, discovery/audit observer records, boundary probes, additional read-only 1/5-step curves and resource summaries.
- `environment_metrics.csv`: averages of two initializations for each environment and policy/rule/context.
- `comparisons.json`: twelve primary and six secondary contrasts, ordinary and simultaneous intervals, Holm adjustment, practical/consistency/retention gates.
- `retention_guards.csv.gz`: each protected endpoint and tolerance for every paired environment, including separate A0/A1 guards.
- Ownership episodes, expert acquisition, capability coverage, version recovery and full probe curves preserve the diagnostic detail behind the report.
- `resources.csv`: measured operation counts and per-run CPU. `resource_ledger.jsonl` accounts for whole scientific commands, including failed attempts; it is the authoritative stage budget record.

The isolated bindings in `adapters.py` reuse the historical learner code while replacing only feasible-map enumeration (and the calibration balanced-only assertion). No inherited file is edited. Same-state objective improvements, actual future prediction gains and measured retention must be interpreted separately.
