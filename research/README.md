# GAUSE completed research investigation

> **Closed on 30 November 2026.** The original algorithm-development investigation has concluded. GAUSE is preserved as a mechanism study and historical baseline. No further experiments or algorithm development are authorized as part of this project.

Start with the [final reassessment](final_reassessment/REPORT.md), [mathematical counterexamples](final_reassessment/MATHEMATICS.md) and [literature/publication assessment](final_reassessment/LITERATURE_AND_OPTIONS.md). The [root README](../README.md) gives the current public summary; [reproduction instructions](../REPRODUCIBILITY.md) explain how to verify the preserved evidence at its original commit.

## Complete study index

| Stage | Main report | Protocol, data and verification |
|---|---|---|
| Original audit | [Independent review](initial_review/audit/01_independent_review.md), [math and implementation audit](initial_review/audit/02_math_and_implementation_audit.md) | [Initial review index](initial_review/README.md) |
| Reviewer reconciliation, SI null and memory controls | [Reconciliation report](reconciliation/REPORT.md) | [Independent verification](reconciliation/results/independent_verification.json), [tabular pilot tables](../mechlab/results/pilot/pilot_tables.md) |
| Capacity-matched linear pilot | [Results](linear_pilot/RESULTS.md) | [Specification](linear_pilot/SPECIFICATION.md), [60-run table](linear_pilot/results/pilot_v1/run_metrics.csv) |
| Neural go or no go | [Results](neural_pilot/REPORT.md) | [Study index](neural_pilot/README.md), [verification](neural_pilot/VERIFICATION.md) |
| Assignment discovery versus continued adaptation | [Results](assignment_followup/REPORT.md) | [Study index](assignment_followup/README.md), [protocol](assignment_followup/PROTOCOL.md) |
| Quality-gated competition | [Results](quality_gate/REPORT.md), [mathematics](quality_gate/MATHEMATICS.md) | [Study index](quality_gate/README.md), [protocol](quality_gate/PROTOCOL.md) |
| Practical interference allocation | [Results](interference_allocation/REPORT.md), [literature](interference_allocation/LITERATURE.md) | [Study index](interference_allocation/README.md), [protocol](interference_allocation/PROTOCOL.md) |
| Final privileged allocation | [Results](privileged_rollout/REPORT.md) | [Study index](privileged_rollout/README.md), [protocol](privileged_rollout/PROTOCOL.md), [verification](privileged_rollout/VERIFICATION.md) |
| Consolidation and closure | [Final research report](final_reassessment/REPORT.md) | [Offline analysis and options](final_reassessment/README.md), [documentation closure](../docs/DOCUMENTATION_CLOSURE.md) |

The studies distinguish useful capability protection from competitive-affinity claims. Fixed ownership explained the linear result. The quality gate repaired a local score defect but failed overall criteria. Damage improved gain-only allocation, yet practical and privileged gain-minus-damage both lost to ordinary matching on the final synthetic neural benchmark. The final privilege added 24 trajectories and reused 96 controls; it did not establish reliable overall benefit over matching.

The final experimental checkpoint recorded 171 passing tests. That is a historical verification result, not a new test run during documentation closure. Earlier reports and study READMEs retain the status, test counts and proposed next steps from their own checkpoints. **Any “next stage,” pending study or continuation in those files is superseded by this closure.** Their bytes, source locks and raw results have been retained.

## Mechanism program at closure

The tabular pilot explored multiple mechanism variants, and the later neural work pursued selected questions. This is **not comprehensive completion of M1–M6**.

| Mechanism | Scope actually reached |
|---|---|
| M1, method selection | Historical/tabular implementations and audit evidence exist. Method selection is absent from the fixed-architecture neural regressors; no comprehensive new M1 study was completed. |
| M2, training-assignment score | Focused neural comparisons, quality gating and practical/privileged one-step utility tests were completed. They do not cover every possible scoring mechanism. |
| M3, allocation rule | Later neural studies required one committed recipient update per round; no comprehensive sharing/allocation sweep was completed. |
| M4, affinity dynamics | Present in V4-derived controls and historical/tabular variants; no dedicated comprehensive neural M4 sweep was completed. |
| M5, adaptation triggers | Staleness controls were audited in the tabular work. Later changed-return studies measured adaptation outcomes but did not complete a separate detection/trigger/response program. |
| M6, interactions and generalization | Bounded follow-ups were completed; the proposed full factorial selection and broad validation program were not. |

The [original protocol](../docs/mechanism_investigation/PROTOCOL.md) and [initial revised protocol](initial_review/audit/03_revised_protocol.md) remain historical proposals. Their unexecuted components are not scheduled work. No world-model/control extension or GAUSE v5 was developed.

## Data scope and reproducibility

These later tabular, linear and neural mechanism tests use controlled synthetic generators. They are distinct from the historical domain and image/gas-sensor experiments in [experiments](../experiments/README.md). Small environment counts, reused development evidence, finite probes and the privileged information contract limit generalization. The [final report](final_reassessment/REPORT.md) states these limitations and the publication assessment.

Use [REPRODUCIBILITY.md](../REPRODUCIBILITY.md) for the current entry point. Old delivery verifiers intentionally include hashes of the former root README and other documentation, so run those checks in the pinned pre-closure research snapshot. Their manifests have not been rewritten to conceal the documentation changes.
