# GAUSE reconciliation and completed allocation pilot

**The approved stage is complete.** The V4-derived allocator protects specialists against drift-related interference, but its learned models are exactly the same as fixed assignment up to learner relabeling. This task does not establish a competition advantage over a good fixed map. The next recommendation is a bounded neural go/no-go with nontrivial assignment, not the full mechanism sweep.

## Read in this order

1. [Completed pilot and interpretation](linear_pilot/RESULTS.md) — what happened, why the small apparent gain is a serving-tie effect, and remaining confounds.
2. [Reconciliation with Reviewer 2](reconciliation/REPORT.md) — independently checked claims and limitations in the supplied framework.
3. [Exact reference specification](linear_pilot/SPECIFICATION.md) — symbols, equations, operation order, feedback, resource contract and measurements.
4. [Correction ledger](linear_pilot/CORRECTIONS.md) — bug fixes versus algorithm/design changes, including what remains deferred.
5. [Proposed neural go/no-go](linear_pilot/NEXT_STAGE.md) — parameter-matched architecture, strong baselines, budget and stopping criteria. **Not executed.**

The [earlier independent audit](initial_review/README.md) is also archived here, including its three reports, diagnostic source/output and original integrity manifest. Those files preserve the initial review checkpoint; the completed pilot above supersedes its pending-work status.

## Results and figures

- [Summary table](linear_pilot/results/pilot_v1/summary_table.md), [all 60 run metrics](linear_pilot/results/pilot_v1/run_metrics.csv), [aggregate table](linear_pilot/results/pilot_v1/aggregate.csv), [paired environment differences](linear_pilot/results/pilot_v1/paired_vs_fixed.csv).
- [All 1,800 evaluation events](linear_pilot/results/pilot_v1/event_metrics.csv), [return/recovery table](linear_pilot/results/pilot_v1/recovery.csv), [recipient counts](linear_pilot/results/pilot_v1/block_allocations.csv), [exact permutation/tie diagnostic](linear_pilot/results/pilot_v1/allocation_diagnostics.json).
- [Cumulative errors](linear_pilot/figures/prequential.png), [return/recovery](linear_pilot/figures/recovery.png), [every individual run](linear_pilot/figures/individual_runs.png). Matching PDF exports are beside each PNG.
- [Locked protocol](linear_pilot/results/pilot_v1/protocol_lock.json), [run records](linear_pilot/results/pilot_v1/runs.jsonl), [validation](linear_pilot/results/pilot_v1/validation.json), [69-test result](linear_pilot/results/tests_final.txt).
- [Reviewer verification](reconciliation/results/independent_verification.json), [independent 14-environment table](reconciliation/results/independent_T1.csv), [historical retention rerun](reconciliation/results/historical_retention.json), [preservation check](reconciliation/results/integrity.json).

Each directory under `linear_pilot/results/pilot_v1/runs/` contains `summary.json`, `events.json`, `trace.npz` and `checkpoint.npz`. `trace.npz` holds all per-round pre-update losses, prediction-server and update-recipient indices, scores, post-update quality, and all weight/EMA/log-affinity states. Use `numpy.load(path, allow_pickle=False)`. Checkpoints also store the full trace prefix and scientific identity for exact interrupted-run resumption. Timing for a resumed run covers its final invocation segment; the delivered original runs were uninterrupted.

The run source bytes are archived under `linear_pilot/results/pilot_v1/source/`. The locked source fingerprint is `8a6d069d6474b091126838cab65576f5e70b9ccf2a3776b2374e488c4dfcbc08`. Manifests retain the actual platform, dependency versions, code base, timestamps and resource definitions.

## Run locally

From the isolated repository root:

```sh
cd '/Users/yuhaoli/Desktop/PhD 方向🧭/GAUSE-reconciled-pilot'
.venv/bin/python -m pytest -c mechlab/pytest.ini mechlab/tests research/linear_pilot/tests -q
.venv/bin/python -m research.reconciliation.verify_reviewer
.venv/bin/python -m research.linear_pilot.run --workers 2
.venv/bin/python -m research.linear_pilot.analyze
```

The run command verifies and skips completed runs. To perform a fresh repeat without overwriting the completed pilot:

```sh
.venv/bin/python -m research.linear_pilot.run --workers 2 --out research/linear_pilot/results/repeat_v1
```

The analysis command targets the delivered `pilot_v1` directory. The fresh repeat contains its own complete `runs.jsonl`, per-run metrics and traces for comparison. Changing the scientific source or config causes the old output lock to reject the run; choose a new output directory and retain the previous one.

The historical supplemental checks can be repeated without modifying old result files:

```sh
.venv/bin/python mechlab/audit/audit2.py . > research/reconciliation/results/historical_retention_repeat.json
.venv/bin/python mechlab/audit/audit4.py . > research/reconciliation/results/reviewer_null_repeat.txt
```

The current environment already works. For a fresh installation, use Python 3.12 and install the four pinned packages in [requirements.txt](requirements.txt) into a new virtual environment. Torch, CUDA, a cloud account and robot datasets are unnecessary for this completed pilot. Do not run the repository's full upstream experiment suite just to reproduce this stage. Use the explicit isolated pytest config shown above; the historical top-level config assumes a coverage plugin not needed here.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r research/requirements.txt
```

Exact historical reruns depend on NumPy RNG behavior; the delivered version is 2.3.5. Reviewer 2's saved metrics used a different NumPy version but all 24 selected reruns matched to their saved precision. Process RSS units in the runner follow this macOS execution environment (bytes); a Linux port must convert `ru_maxrss` from KiB before interpreting that field. This does not affect model results or the delivered macOS measurements.

## Completion boundary

- 48/48 primary runs and 12/12 supplementary runs completed.
- 69 tests passed; complete raw traces, reports and exportable plots retained.
- The 316 historical tracked files match the pinned upstream bytes in both local clones; Reviewer 2's 24 added tracked files are unchanged.
- Research branch: `codex/reconciled-pilot`. Publication to GitHub was subsequently authorized by the user; it is separate from merging into `main`. No main merge, historical-result overwrite, cloud job, neural experiment, full M1–M6 sweep or control extension was performed.

Negative results and qualifications are part of the deliverable. Nothing in this stage requires a positive outcome or a forced GAUSE redesign.
