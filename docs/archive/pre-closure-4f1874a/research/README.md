# GAUSE mechanism investigation: completed research stages

**Latest completed stage: [neural allocation go/no-go](neural_pilot/README.md).** All 144 reporting runs are complete and all 102 combined tests pass. The homogeneous setting shows useful allocation behavior but fails the joint retention/adaptation screen; the heterogeneous setting gives negative screening evidence for the selected V4-derived rule. Neither warrants a general GAUSE superiority claim or the full mechanism sweep.

## Read in this order

1. [Neural results and interpretation](neural_pilot/REPORT.md) — prediction gains, retention failures, paired environment results, serving diagnostics and the recommended next question.
2. [Neural experimental specification](neural_pilot/SPECIFICATION.md) — task/model mathematics, six matched-capacity baselines, causal serving and predefined criteria.
3. [Neural verification and provenance](neural_pilot/VERIFICATION.md) — 102 tests, source locks, complete raw outputs and preservation checks.
4. [Completed linear pilot](linear_pilot/RESULTS.md) — why its apparent prediction advantage was a serving-tie effect, despite functional specialization and retention.
5. [Reviewer 2 reconciliation](reconciliation/REPORT.md) and [initial independent audit](initial_review/README.md) — the evidence and corrections that motivated these studies.

The historical [neural proposal](linear_pilot/NEXT_STAGE.md) remains unchanged as a record of what was proposed after the linear pilot. Its “next stage” status is superseded by the completed neural study above. Previous reports retain their original checkpoints; the research index records current status.

## What has been completed?

| Stage | Completed work | Scientific conclusion |
|---|---|---|
| Historical/reviewer audit | Canonical-loop reconciliation, null-model and retention checks, matched tabular results | Earlier evidence does not by itself isolate competition from memory and adaptation rules |
| Linear allocation pilot | 48 primary plus 12 supplementary runs; 69 tests at that checkpoint | Useful modular retention, but learned models match good fixed assignment up to learner relabeling |
| Neural allocation screen | Preflight, profiling, separate development, 144 reporting runs and 102 combined tests | Homogeneous: inconclusive joint benefit; heterogeneous: negative screening evidence for the selected rule |

This is **not a completed M1–M6 sweep**:

| Mechanism | Current status |
|---|---|
| M1, method selection | Absent from the fixed-architecture neural regressors |
| M2, training assignment score | Investigated in bounded comparisons; a narrow assignment follow-up is recommended |
| M3, allocation rule | Held at one update recipient per round; no sharing sweep |
| M4, affinity dynamics | Included in the V4-derived rule, but not isolated in a dedicated neural ablation |
| M5, adaptation triggers | No new trigger/refresh sweep in this neural study |
| M6, interactions/generalization | No full factorial or broad validation suite completed |

The proposed 96-run follow-up in the neural report has **not started**. It would compare continued adaptation with freezing V4's discovered grouping after the first task cycle, using fresh environments. The present authorization ends with the completed study and its publication to GitHub main.

## Data, figures and reproducibility

The [neural study index](neural_pilot/README.md) links all raw and aggregate outputs, eight PNG/PDF figure pairs, exact source/config locks and reproduction commands. Its [144-run table](neural_pilot/results/reporting/run_metrics.csv), [paired comparisons](neural_pilot/results/reporting/paired_comparisons.csv), [screening decisions](neural_pilot/results/reporting/decisions.json) and [runtime manifest](neural_pilot/results/reporting/manifest.json) are the current results.

The linear pilot's [60-run table](linear_pilot/results/pilot_v1/run_metrics.csv), [source/protocol lock](linear_pilot/results/pilot_v1/protocol_lock.json), [permutation/tie diagnostic](linear_pilot/results/pilot_v1/allocation_diagnostics.json) and [results report](linear_pilot/RESULTS.md) remain unchanged. Its original reproduction instructions are also preserved in [the preceding research-index commit](https://github.com/HowardLiYH/GAUSE/blob/28b054dd4cf53bf11049a6a123f00b7a45c6d3c3/research/README.md).

From the repository root, with Python 3.12 and [pinned dependencies](requirements.txt):

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r research/requirements.txt
.venv/bin/python -m research.neural_pilot.verify --delivery
.venv/bin/python -m pytest -c mechlab/pytest.ini mechlab/tests research/linear_pilot/tests research/neural_pilot/tests -q
```

Verification reads delivered artifacts; it does not launch the experiments. A full Git history containing the preservation references is needed for historical checks. Follow the neural study's scratch-checkout instructions for fresh experiments rather than overwriting delivered manifests.

All 316 upstream tracked files, 24 Reviewer 2 additions and prior research artifacts are preserved. Only this current index and the [delivery manifest](delivery_manifest.json) advance alongside the new neural directory. Negative findings are retained. No new GAUSE version, world-model/control extension, paid compute or GPU job was initiated.
