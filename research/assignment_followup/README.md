# Completed assignment discovery versus adaptation follow-up

**120 reporting trajectories complete; 115 tests pass.** Continuing the V4-derived competition does not establish a joint prediction/retention benefit over freezing its discovered assignment. Simple matching finds the intended grouping in all 12 acquisition trajectories, while GAUSE does so in 8. Matching's continuous and frozen trajectories are identical in all 24 reporting pairs. These observations favor a simpler working reference and a targeted reconsideration of the current assignment score, with substantial uncertainty and protection exceptions documented below.

## Read first

1. [Results, mechanism explanation and recommendation](REPORT.md).
2. [Locked protocol](PROTOCOL.md), including causal comparisons, map extraction, balanced seed selection and statistical criteria.
3. [Verification and provenance](VERIFICATION.md).
4. [Summary table](results/reporting/summary.md), [paired environment effects](results/reporting/paired_comparisons.csv) and [condition-wise decisions](results/reporting/decisions.json).

This is an isolated follow-up to [the previous neural screen](../neural_pilot/README.md) at commit `9d35cae052317b9a30045bc3e24a3b2b5632c516`. Every one of that commit's 1,654 files remains unchanged, including previous indexes and delivery manifests. This directory is the current follow-up's index; earlier documents retain their original checkpoint status.

## Design and artifacts

Six fresh environments, two initializations, two return conditions and five arms produce 120 trajectories. Each arm uses two homogeneous tanh networks, 448 parameters, 900 updates, the unchanged generator and causal serving rule. Continuous and frozen branches share actual copied checkpoints after 400 acquisition updates. The primary endpoint is prediction error during the remaining 500 updates.

| Artifact | Purpose |
|---|---|
| [Environment selection](results/environment_selection.json) | Performance-independent seed scan and two environments per unlabeled task grouping |
| [Design lock](results/design_lock.json), [lock timestamp](results/lock_timestamp.json), [reporting start](results/reporting/start_lock.json) | Sources, inherited settings, protocol hash and pre-report provenance |
| [Source snapshot](results/source/) | Exact training/generator dependencies and protocol used by the runs |
| [Profiling manifest](results/profile/manifest.json), [projection](results/profile/projection.json) | Ten representative trajectories and conservative CPU reservation |
| [Reporting records](results/reporting/runs.jsonl), [run metrics](results/reporting/run_metrics.csv) | All identities, configurations, metrics, hashes and costs |
| [Aggregate metrics](results/reporting/aggregate.csv), [paired effects](results/reporting/paired_comparisons.csv) | Six environment means, grouping means, t intervals and stratified intervals |
| [Evaluation events](results/reporting/event_metrics.csv) | All 6,480 frozen events, competence matrices and served/best/gap decomposition |
| [Discovery maps](results/reporting/discovery_maps.csv), [block assignments](results/reporting/block_assignments.csv) | Extracted maps, balance/grouping and actual training recipients |
| [Gradient alignment](results/reporting/gradient_alignment.csv), [interaction](results/reporting/interaction.csv) | Diagnostic gradients and discovery-method × continuation contrast |
| [First-B score diagnostic](results/reporting/first_B_posthoc_diagnostic.csv) | Explicitly post-hoc explanation from saved states; no new fits |
| [Reporting manifest](results/reporting/manifest.json), [dispatch ledger](results/reporting/budget_ledger.json) | Actual CPU, wall time, shared-prefix accounting and conservative interruption charges |
| [Raw validation](results/reporting/validation.json), [full verification](results/verification_final.json), [test log](results/tests_final.txt) | Integrity, exact branching, preservation and implementation checks |

Seven figures have PNG previews and matching PDF exports: [prediction](figures/prediction.png), [paired effects](figures/paired_effects.png), [dormant retention and serving](figures/retention_decomposition.png), [recovery](figures/recovery.png), [interference/transfer](figures/interference.png), [assignment history](figures/assignments.png) and [discovery grouping](figures/discovery_grouping.png). Matching and frozen-matching curves overlap exactly. The assignment-history example is the predetermined lowest reporting seed and initialization, not a selected best case; every run is available in the tables/traces.

## Raw layout and meanings

Each directory under `results/reporting/runs/` contains `summary.json`, `trace.npz`, `events.json` and `checkpoint.npz`. Non-static arms additionally have a byte-identical copied `branch_start.npz` and `fork.json`, linking to the parent checkpoint and serving/allocation random tapes. `results/reporting/cells/` holds 24 five-arm execution groups, their 48 parent prefixes and immutable random tapes.

Load NPZ files with `numpy.load(path, allow_pickle=False)`. Traces retain all 900 rounds, including the common first 400. `winner_id` is the learner that trains; `server_id` is the learner that supplied the already-scored prediction. They need not agree. `assignment` records each task's last actual recipient; `declared_map` is meaningful as an allocation state for matching/static/frozen arms, not continuous GAUSE. Scores stored for matching are competence values; matching's choice is made by its balanced optimization objective, not an argmax of that trace field.

The five evaluation targets are original A/B/C/D and changed A. Each event's `targets` field selects the currently relevant four. `theta` retains all model weights at 54 evaluation checkpoints; full per-round weights are not duplicated. Per-round diagnostic before/after losses are retained. `dormant_delta` contains every task's change, but aggregate damage/transfer uses only previously seen inactive tasks after round 400.

`mse_post_best_minibatch` is a hindsight minimum using observed targets, not an available prediction server. The held-out best-learner metrics are also offline diagnostics. Neither alters training. `zero_shot_all` and `zero_shot_all_best` are recomputed by analysis from all return events; unchanged-target metrics exclude A returns in the changed condition.

The statistical relative effect is the **mean of six environment-wise ratios**, not the ratio of overall means. Negative candidate-minus-baseline values favor the candidate. Zero/negative baseline metrics such as switch counts or net transfer have blank relative-effect fields; absolute paired differences are still reported. Repeated rounds, probe checkpoints and the two initializations are not counted as extra independent environments.

## Verify without starting experiments

Use Python 3.12 and the existing [pinned requirements](../requirements.txt). From a full repository clone containing the prior study commit:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r research/requirements.txt
.venv/bin/python -m research.assignment_followup.verify --delivery
.venv/bin/python -m pytest -c mechlab/pytest.ini mechlab/tests research/linear_pilot/tests research/neural_pilot/tests research/assignment_followup/tests -q
```

The verifier is read-only and does not fit models or rewrite timings. The tests run small correctness checks. A ZIP or a shallow clone that omits the prior commit cannot perform the full historical preservation check. For statistical/figure reproduction from raw data:

```sh
.venv/bin/python -m research.assignment_followup.analyze
```

Analysis rewrites derived CSV/JSON/figures; use a scratch checkout to preserve delivered checksums. PDF creation timestamps can change without a change in scientific values. The first-B explanation is labeled post-hoc; all benefit/protection thresholds remain those in the locked protocol.

## Fresh reproduction in a separate checkout

Keep the published artifacts intact in the working repository. In a separate clone at this study's publication commit, install the pinned requirements and preserve the supplied follow-up results under another name:

```sh
mv research/assignment_followup/results research/assignment_followup/results_delivered
.venv/bin/python -m research.assignment_followup.study lock
.venv/bin/python -m research.assignment_followup.study profile
.venv/bin/python -m research.assignment_followup.study report
.venv/bin/python -m research.assignment_followup.analyze
```

Compare scientific metrics against `results_delivered`; timestamps, CPU/RSS measurements and hashes containing runtime metadata will differ. Scientific execution source fingerprint: `6de52ec57b7d192f58c8f1e6c86faf8e07679c930416e016cf3724acbe610303`. Exact delivered trajectories use Python 3.12.14, NumPy 2.3.5 and macOS arm64; floating-point behavior near decision ties can depend on BLAS/platform versions.

Completed runs are hash-checked and reused. Reinvoking a completed phase verifies its records without replacing its original invocation timing. Partial prefixes/branches resume from checkpoints. Dispatch reservations remain charged if an interrupted attempt has no completed timing entry. Per-branch tail timings describe the completed invocation segment; the dispatch ledger conservatively accounts for unknown interrupted work. The delivered experiments were uninterrupted and have no unresolved reservations.

Logged experiments used **108.54 CPU-seconds**, including profiling; reporting took **51.76 wall-clock seconds** with two workers. Actual unique reporting updates were 88,800 because discovery prefixes were shared, while each of 120 conceptual trajectories still received 900 updates. Per-run amortized compute costs exclude some cell-level serialization/stream setup; the cell-level CPU totals are the budget accounting source.

## Stopping boundary

The authorized follow-up is complete. The next recommendation is a simpler assignment reference and, only if separately approved, a targeted M2 investigation of the commitment score's rejection of useful reuse. No further experimental sweep, M4 ablation, serving intervention, world-model/control application or GAUSE v5 work has begun.
