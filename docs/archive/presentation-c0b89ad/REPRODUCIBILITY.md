# GAUSE evidence verification and reproduction

> **Research status: closed.** These instructions support inspection and independent reproduction of preserved evidence. They are not an active experiment plan. The documentation closure changed no algorithm, dataset, result, source lock, experiment runner or previous verification artifact.

Read the [final reassessment](research/final_reassessment/REPORT.md), [complete study index](research/README.md) and [documentation closure record](docs/DOCUMENTATION_CLOSURE.md) before interpreting results. Historical manuscripts and the old reproduction guide are retained in the [versioned archive](docs/archive/README.md).

## Choose the correct research version

The completed experimental investigation is pinned at commit **`4f1874ab562d8682071f47677a983c168a2057f2`**. It contains the final privileged diagnostic and reassessment, before public-facing documentation was updated.

Several historical verifiers deliberately check earlier documentation as well as scientific files. Updating the README makes those old full-snapshot checks fail on current `main`, even though their experimental artifacts are unchanged. Their expected hashes and manifests have been preserved. Verify them in a separate checkout of the pinned commit; do not rewrite historical hashes or overwrite current documentation to make an old check pass.

The current [closure manifest](docs/closure_manifest.json) records each revised document, its original archive copy and hashes. The [closure verification instructions](docs/DOCUMENTATION_CLOSURE.md#read-only-preservation-check) check current documentation and preservation without running models.

## Verify the completed research snapshot

A full Git history is required for checks against earlier commits. From an existing clone, the following creates a separate checkout; choose an unused directory if the example name already exists:

```sh
git worktree add --detach ../GAUSE-research-snapshot 4f1874ab562d8682071f47677a983c168a2057f2
cd ../GAUSE-research-snapshot
python3.12 -m venv .venv
.venv/bin/python -m pip install -r research/requirements.txt
.venv/bin/python -m research.privileged_rollout.verify --delivery
.venv/bin/python -m research.final_reassessment.verify
```

These two verifier entry points read saved files, hashes, tables and decisions; they do not launch training or generate new assessment samples. The recorded research environment was Python 3.12.14, NumPy 2.3.5, SciPy 1.18.1, Matplotlib 3.11.2 and pytest 9.2.0 on macOS ARM64. The [pinned dependency file](research/requirements.txt) and stage records describe that environment. No GPU or robot data is required for these checks. Hardware-specific timings are measurements of the original run, not performance guarantees.

The final experimental checkpoint recorded **171 passing tests**, 24 new privileged trajectories and 96 reused controls. Documentation closure uses file/link checks rather than rerunning scientific tests, since some tests execute small training trajectories. See [the original test output](research/privileged_rollout/results/tests_final.txt) and [experimental verification](research/privileged_rollout/VERIFICATION.md).

## Reproduce a particular study

| Evidence | Instructions and interpretation |
|---|---|
| Original audit and tabular reconciliation | [Initial review](research/initial_review/README.md), [reconciliation report](research/reconciliation/REPORT.md), [historical mechlab workspace](mechlab/README.md) |
| Linear and neural pilots | [Linear specification](research/linear_pilot/SPECIFICATION.md), [neural study instructions](research/neural_pilot/README.md) |
| Discovery, quality gate and interference | [Assignment study](research/assignment_followup/README.md), [quality gate](research/quality_gate/README.md), [interference allocation](research/interference_allocation/README.md) |
| Final privileged diagnostic | [Protocol](research/privileged_rollout/PROTOCOL.md), [study instructions](research/privileged_rollout/README.md), [raw records](research/privileged_rollout/results/reporting/runs.jsonl), [paired estimates](research/privileged_rollout/results/reporting/paired_comparisons.csv) |
| Saved-data consolidation | [Mathematics](research/final_reassessment/MATHEMATICS.md), [offline analysis description](research/final_reassessment/README.md) |
| Historical real-data and synthetic pipelines | [Experiment catalog](experiments/README.md), [data scope](data/README.md), [original guide](docs/archive/pre-closure-4f1874a/REPRODUCIBILITY.md) |

Stage-specific runners, reconstruction scripts and analysis commands remain available for independent reproduction. Some generate samples, recompute candidate updates or rewrite outputs. They are distinct from the two read-only delivery checks above. Use the pinned source and a disposable, separate checkout/output directory; preserve delivered results, locks and manifests. Historical “run all” instructions do not reproduce every subsequent study and are not a universal recipe for this repository.

## Interpret the records under their own contracts

The tabular pilot's nominal post-update gap is not the later causal pre-update neural prediction metric. A high SI is not evidence of accuracy or retained capability. Matching total parameter counts or committed updates does not equalize all computation, information or function classes. The privileged diagnostic has extra observation access and is not a deployable baseline or global oracle.

Historical domain datasets and reported image/gas-sensor studies are separate from the later generated regression benchmarks. Dependencies, seed hierarchies, data access and outcomes are specified per study. The final documentation closure did not download datasets, rerun experiments, reconfirm every historical external data source or create a new release.
