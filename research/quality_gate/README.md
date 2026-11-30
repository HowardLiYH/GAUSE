# Quality-gated M2 investigation

Read [REPORT.md](REPORT.md) for the outcome, [MATHEMATICS.md](MATHEMATICS.md) for the score-exclusion proof, [PROTOCOL.md](PROTOCOL.md) for the locked design, and [VERIFICATION.md](VERIFICATION.md) for checks and limitations.

The fixed delta=.05 gate improves grouping and some prediction averages but fails the joint benefit/retention criterion. It does not establish an advantage over adaptive matching. This directory is an additive research checkpoint; prior algorithms, results, indexes and delivery manifests remain unchanged.

## Contents

| Path | Purpose |
|---|---|
| `core.py` | Four conditional arms; read-only probes and discarded alternative updates |
| `math_check.py` | Algebra/boundary checks and previous saved first-B score decomposition; no training sweep |
| `study.py` | Locked, resumable two-worker runner with CPU reservation ledger |
| `analyze.py` | Predefined paired statistics, descriptive diagnostics and eight figures; no training |
| `verify.py` | Hash checks and reconstruction from stored traces/weights; no training |
| `tests/test_gate.py` | 21 new mechanism/invariance checks |
| `results/design_lock.json`, `results/source/` | Prereport design and exact scientific-source snapshots |
| `results/mathematics/` | Previous-state decomposition and mathematical checks |
| `results/profile/` | Eight profile trajectories and conservative CPU projection |
| `results/reporting/` | 96 trajectories, manifests, aggregate tables and decisions |
| `figures/` | Eight visually inspected PNG/PDF pairs |
| `DELIVERY_MANIFEST.json` | SHA-256 of all delivered files in this checkpoint, excluding itself |

## Reproduce without additional training

From the repository root with the existing pinned environment in `research/requirements.txt`:

```sh
.venv/bin/python -m research.quality_gate.verify --delivery
```

This validates the shipped results and manifest. To regenerate mathematical checks, tables and figures in a separate copy (rewriting deterministic data outputs and potentially platform-dependent figure bytes):

```sh
.venv/bin/python -m research.quality_gate.math_check
.venv/bin/python -m research.quality_gate.analyze
.venv/bin/python -m research.quality_gate.verify
```

Original test command:

```sh
.venv/bin/python -m pytest -c mechlab/pytest.ini -q mechlab/tests research/linear_pilot/tests research/neural_pilot/tests research/assignment_followup/tests research/quality_gate/tests
```

The archived result is `results/tests_final.txt`: 136 passed. The test suite includes short controlled fixtures, not additional reporting sweeps.

## Original execution order

Mathematical derivation and saved-state verification preceded implementation. Unit verification preceded `study lock`, then `study profile`, then `study report`. The reporting start lock records the design digest and timestamp before results existed. Source files in the design lock must not be changed after locking.

```sh
.venv/bin/python -m research.quality_gate.study lock
.venv/bin/python -m research.quality_gate.study profile
.venv/bin/python -m research.quality_gate.study report
```

Completed runner invocations validate and reuse the existing per-cell results; they do not silently retrain them. Checkpoints resume within the same identity and random tape. Interrupted dispatch reservations remain charged until accounted for. The delivered study has no unresolved reservations. The protocol's stopping boundary forbids automatic new sweeps or modifications.

## Table and raw-data semantics

The reporting `runs.jsonl` contains 96 run identities, scalar metrics, resource accounting and raw-file SHA-256 values. Each cell stores `shared_A.npz`, `random_tapes.npz` and prefix metadata. Each run has its byte-identical `branch_start.npz`, fork metadata, final checkpoint, round trace and 54 probe events with weights.

`trace.npz` stores original-score counterfactual scores on **all arms**; that field is not the competence-only or matching objective. Gate/original/competence IDs are all same-state counterfactuals; `winner_id` is actual learning. Eligibility uses pre-update minibatch quality; `q_post` is the independent post-update quality used by EG. IDs remain persistent identities, not arbitrary matrix-row labels.

`noise_quality`, `noise_eligibility` and `noise_gated_id` contain two diagnostic batch replicates, never training feedback. Their exact inputs can be regenerated with `NoiseProbes(Stream(...))`; each identity stores their content hash. `shadow_*` fields are meaningful only where `shadow_applicable` is true. Elsewhere their zero padding is not an observation.

The primary metric is `mse_primary` (rounds 100–899). `mse_post` and `mse_post_discovery` both mean rounds 400–899 and are retained for compatibility with the previous metric implementation. `mse_total` includes the shared prefix. `A_after_B` probes original A immediately after the first B block. Best-available metrics use evaluator-only targets; serving gaps subtract best-available loss from the unchanged causal server's loss.

`paired_comparisons.csv` averages initialization pairs within environments, then computes six paired effects. Ratios for nonpositive denominators are blank. `phase_metrics.csv` and `phase_aggregate.csv` separate new acquisition, unchanged returns and changed A; same-state gate metrics on other arms are counterfactual diagnostics. Phase aggregate values are equal-weight averages over runs (equivalently, balanced initialization then environment averages); the `actual_quality_shortfall_max` column averages per-run maxima and is not the global maximum. The verified global gated maximum is in `verification_final.json`.

`block_metrics.csv` exposes per-block prediction, acquisition and retention probes. `discovery_maps.csv` uses the dominant last-50-round recipient per task for implicit allocation and the declared balanced map for matching. `block_assignments.csv`, `gradient_alignment.csv` and `event_metrics.csv` expose all assignments and probe matrices. Final grouping after drift is only a coarse diagnostic.

`shadow_updates.csv` records every discarded original-winner alternative and the predefined local-domination predicate. `shadow_aggregate.csv` pools override events within each environment/phase for descriptive plots, so these dots are not paired inferential endpoints. Acquisition and all pre-drift learning are duplicated across return conditions; do not count them twice as independent evidence.

`learning_behavior_comparison.csv` compares actual gated and competence-only recipient sequences, served losses and final model parameters. It does not equate affinity states, which have different update rules in these arms.
