# Completed neural allocation go/no-go

**144/144 reporting runs; 102 tests passed.** The homogeneous setting gives an allocation signal but fails the joint retention/adaptation screen: **inconclusive**. The heterogeneous setting gives **negative screening evidence** for the selected V4-derived rule. Neither result justifies the full M1–M6 sweep or a general superiority claim.

The study used the local Mac CPU, two workers and no GPU/cloud service. Logged experimental work, including retained preliminary runs, used **187.94 CPU-seconds** against a 7,200-second ceiling. Reporting used 140.11 worker CPU-seconds and 80.35 wall-clock seconds. Tests, analysis and publication are separate from those experimental timings.

## Read in this order

1. [Results and scientific interpretation](REPORT.md): gains, negative findings, uncertainty, serving versus retained capability, and a narrow proposed M2 follow-up.
2. [Final specification](SPECIFICATION.md): generators, mathematics, all six baselines, causal operation order, resource matching and locked criteria.
3. [Verification record](VERIFICATION.md): tests, integrity, pre-report corrections and limits of reproducibility.
4. [Summary table](results/reporting/summary.md), [paired environment comparisons](results/reporting/paired_comparisons.csv) and [machine-readable decisions](results/reporting/decisions.json).

Four labeled nonlinear tasks share two neural learners. Six arms compare fixed, development-selected fixed, competence-only, V4-derived, adaptive matching and a genuinely shared monolith. All have 448 trainable scalars and 900 SGD updates on 14,400 examples. The monolith performs more arithmetic per update; operation proxies and actual timings are reported rather than claiming exact compute equality.

There are three independent reporting environments and two initializations, with unchanged/changed returns and homogeneous/heterogeneous architectures: 3 × 2 × 2 × 2 × 6 = 144 runs. The two initialization seeds are averaged within each environment for uncertainty. Checkpoints and rounds are not extra independent replications.

## Artifacts and figures

| Artifact | Contents |
|---|---|
| [Preflight](results/preflight/results.json) | Learnability, complementary capabilities and genuine shared-parameter interference |
| [Development selection](results/development/selections.json) | All six candidates per tunable arm and selected configurations |
| [Design/source lock](results/design_lock.json), [reporting lock](results/reporting/protocol_lock.json) | Frozen source hashes, seeds, resource budget and decision rules |
| [Pre-report narrative](results/reporting/pre_reporting_specification.md), [narrative lock](results/reporting/specification_lock.json) | The specification preserved before reporting began |
| [Run records](results/reporting/runs.jsonl), [run metrics](results/reporting/run_metrics.csv) | All 144 identities, configurations, hashes, outcomes and resources |
| [Evaluation events](results/reporting/event_metrics.csv) | 7,776 frozen evaluations, including cross-task competence matrices |
| [Aggregate table](results/reporting/aggregate.csv) | Means, each environment's value and descriptive cluster intervals |
| [Mechanism metrics](results/reporting/mechanism_metrics.csv) | Transfer/damage, grouping, mismatch streaks, switches and tie effects |
| [Assignments](results/reporting/block_assignments.csv), [gradient alignment](results/reporting/gradient_alignment.csv) | Per-block training allocation and diagnostic task-gradient relationships |
| [Serving diagnostic](results/reporting/serving_diagnostic.csv) | Post-hoc served loss versus offline best available capability; never an allocator input |
| [Runtime manifest](results/reporting/manifest.json), [validation](results/reporting/validation.json), [final integrity check](results/verification_final.json) | Environment, measured costs and artifact checks |

Figures are available as PNG and matching PDF exports: [online prediction](figures/prequential.png), [paired environments](figures/paired_environments.png), [recovery](figures/recovery.png), [retention](figures/retention.png), [assignments](figures/assignments.png), [local interference/transfer](figures/interference.png), [gradient alignment](figures/gradient_alignment.png) and [competence matrices](figures/competence_matrices.png).

Every reporting run in [results/reporting/runs/](results/reporting/runs/) contains:

- `summary.json`: run identity, stream hash, counts, metrics, resources and raw-file hashes.
- `trace.npz`: 900 rounds of pre-update losses, server/recipient identities, scores, EMA/log-affinity state, assignments and before/after diagnostic losses. Load with `numpy.load(path, allow_pickle=False)`. The unused second-learner row for monolith scores and diagnostics is intentionally NaN.
- `events.json`: 54 frozen evaluations, full competence matrices, model weights, gradient cosines and assignment state. Five targets are original A/B/C/D and changed A; `targets` selects the four currently relevant ones.
- `checkpoint.npz`: full state, trace prefix, events and scientific identity for exact block-boundary resumption.

`assignment` is the last actual recipient for each task (`-1` before acquisition). `declared_map` is the ownership map maintained by fixed/matching arms; it is not an active decision variable in competence/V4. Raw `dormant_delta` includes all four tasks; aggregate dormant measures apply `dormant_mask` to include only previously seen inactive tasks. All weights are retained at the 54 events rather than every round.

Development runs retain every configuration and metric but omit expensive diagnostic traces. Preflight results retain fit-level outcomes. The initial profile/development version and source are archived under [pre_report_v0](results/pre_report_v0/), with its CPU charged in [corrections.json](results/corrections.json).

## Verify the delivered study without running new experiments

From the repository root, using Python 3.12 and the shared [pinned requirements](../requirements.txt):

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r research/requirements.txt
.venv/bin/python -m research.neural_pilot.verify --delivery
.venv/bin/python -m pytest -c mechlab/pytest.ini mechlab/tests research/linear_pilot/tests research/neural_pilot/tests -q
```

The verification command reads existing results and checks source/raw hashes, stream matching, resources, the post-hoc serving calculation and preservation of historical work. It requires normal Git history containing the upstream and preceding research commits; a shallow clone or ZIP does not contain those preservation references. It does not train models or overwrite artifacts. The test command runs small correctness checks, not the full research suite.

To recompute aggregates and figures from the existing raw data:

```sh
.venv/bin/python -m research.neural_pilot.analyze
```

Analysis rewrites derived CSV/JSON/figures, so do it in a scratch checkout if preserving delivery checksums matters. Matplotlib PDF timestamps can change even when scientific values are identical. The experimental source fingerprint is `c43afa7a0cb6188ec929496a05d4e19757475911b4f35bc085e4f7210ec7207e`; post-hoc analysis code is covered by the delivery manifest, separately from the pre-report source lock.

## Fresh experimental reproduction

Use a **separate full clone at the published study commit**, with the pinned dependencies above. In that scratch clone, preserve the delivered neural results under another name before executing the pipeline:

```sh
mv research/neural_pilot/results research/neural_pilot/results_delivered
.venv/bin/python -m research.neural_pilot.preflight
.venv/bin/python -m research.neural_pilot.study profile
.venv/bin/python -m research.neural_pilot.study develop
.venv/bin/python -m research.neural_pilot.study report
.venv/bin/python -m research.neural_pilot.analyze
```

These commands use the locked design, deterministic seeds and development selection. Compare scientific values to `results_delivered`; timing and file hashes containing runtime metadata will differ. A clean reproduction does not repeat the archived superseded profile/development version, so its cumulative CPU accounting is lower. The manual pre-report narrative timestamp and original unit-test logs remain provenance in the delivered directory; a fresh runner does not recreate those historical records.

The runner verifies and reuses matching completed runs and resumes block checkpoints. Reinvoking an already complete phase rewrites that phase's invocation manifest with cached-call wall time; use `verify` for a read-only integrity check. A changed source/config lock rejects incompatible reuse. Cross-platform BLAS differences may change floating-point trajectories, especially near assignment ties; exact saved results use Python 3.12.14, NumPy 2.3.5 and macOS arm64.

## Completion boundary

The audit, linear pilot and this bounded neural screening study are complete. A 96-run follow-up is proposed in the report but **has not started**. There is no full M1–M6 factorial, new GAUSE version, world-model/control extension, GPU run or paid job. Historical GAUSE implementations and previous research artifacts are preserved; the research index advances to this latest stage.
