# Completed linear allocation pilot

**Main finding:** the V4-derived rule protects a useful division of learning, but it provides **no learned-model advantage over fixed assignment** in this setting. Every V4-derived parameter trajectory matches the fixed-assignment trajectory exactly after an optional learner-label swap. Its small numerical prediction advantage comes from two early serving ties, not better training.

The experiment is complete: **48 primary runs plus 12 indexed-monolith controls**, with no missing runs or nonfinite traces. All 69 tests pass (44 inherited plus 25 new). This is a methodological verification pilot, not evidence for a new GAUSE version or universal superiority.

## Design actually executed

Two linear learners, eight float64 weights each; five 200-round blocks A → B → A → B → A; eight examples and one SGD update per round. The two conditions keep A unchanged or change its target to an orthogonal vector at the first return. Three environment seeds and two algorithm seeds are crossed with four allocation arms. The fixed task-indexed monolith adds 12 supplementary runs and is not counted within the original 48.

All arms share raw exogenous draws, full supervised feedback, training/probe allowances and the same causal serving rule. The public prediction is chosen from past loss estimates before the current target is seen. The target may then inform who receives the training update. The learning rate was verified on a separate development seed and locked before comparisons.

See `SPECIFICATION.md` for the equations, exact information contract and resource definitions. The source/config lock and original source snapshots are in `results/pilot_v1/`.

## Primary result

Lower is better. Entries average six runs, but there are only **three independent environments**.

| Allocation | Mean pre-update MSE, unchanged A | Mean pre-update MSE, changed A |
|---|---:|---:|
| Balanced fixed assignment | .05284 | .09459 |
| Round-robin | .41087 | .33769 |
| Competence only | .05112 | .17383 |
| V4-derived | .05112 | .09287 |
| Indexed monolith, supplementary | .05284 | .09459 |

Multiplying these means by 1,000 gives cumulative minibatch error; full-precision cumulative values appear in `summary_table.md` and `run_metrics.csv`. The indexed monolith is bitwise identical to fixed assignment in every trace field, as required by their mathematical equivalence.

![Cumulative prediction error](figures/prequential.png)

The figure is exported as `figures/prequential.png` and `.pdf`. Fixed and V4-derived curves are nearly superimposed.

## Why the apparent .00172 V4 advantage is not a learning improvement

Across every environment and both return conditions:

- With algorithm seed 202, V4 assigns A to learner 0 and B to learner 1. It is exactly identical to fixed assignment in losses and weights.
- With seed 201, V4 assigns A to learner 1 and B to learner 0. Swapping its learner indices makes **all 1,001 recorded parameter states** identical to fixed assignment.
- Only zero-based rounds 1 and 200 have different public prediction losses. They are early observations with tied serving EMAs. The same tie random numbers select a learner index, which corresponds to a different training history after the learner-label swap.
- All later losses coincide. The averaged cumulative difference is −1.71922 over 1,000 rounds, or −.00171922 in mean MSE. It is identical in both conditions.

This is an observed finite-seed interaction between arbitrary learner labels, the first allocation and seeded serving ties. It is not evidence of better representation, retention, adaptation or a general serving advantage. The raw outcome remains reported; the protocol was not changed after seeing it. `allocation_diagnostics.json` records the exact differing rounds and the permutation equality for all 12 V4 runs.

The unchanged condition's competence-only trajectory also matches V4's learned behavior. Affinity is unnecessary for these stable two-task runs.

## Frozen return and recovery

At A's first return, evaluate the frozen server on 256 independent examples, then reevaluate after the listed number of **global single-recipient updates** on returning A. The same probe is reused across checkpoints. Probe MSE may lie slightly below .01 because it is a finite sample; .01 is the population noise floor, not a lower bound on each empirical sample mean.

| Unchanged A | 0 updates | 1 | 5 | 20 | 50 |
|---|---:|---:|---:|---:|---:|
| Fixed | .00968 | .00965 | .00963 | .00958 | .00961 |
| Round-robin | 2.48761 | 2.41908 | 2.18909 | 1.41721 | .64896 |
| Competence | .00968 | .00965 | .00963 | .00958 | .00961 |
| V4-derived | .00968 | .00965 | .00963 | .00958 | .00961 |

| Changed A | 0 updates | 1 | 5 | 20 | 50 |
|---|---:|---:|---:|---:|---:|
| Fixed | 1.84020 | 1.73152 | 1.42343 | .72273 | .15557 |
| Round-robin | 1.76948 | 1.66445 | 1.52222 | 1.03249 | .49176 |
| Competence | 1.84020 | 1.79957 | 1.63855 | 1.12766 | .54446 |
| V4-derived | 1.84020 | 1.73152 | 1.42343 | .72273 | .15557 |

The indexed monolith matches fixed at every checkpoint. All returns, including B's return and A's later return, are available separately in `recovery.csv` and `event_metrics.csv`. The aggregate mean zero-shot-return metric averages three returns per run; it should not be confused with the first-A-return rows above.

Large zero-shot error after A changes is not automatically forgetting. The previously correct A predictor is now being evaluated against a different target, with no opportunity to observe that change yet. The old-A and new-A probes are both saved to distinguish these cases. Round-robin's slightly lower first changed-A zero-shot error does not establish better retention; it had already overwritten the old A function.

## Does the allocation protect another useful function?

Yes. At the end of the first changed-A block, evaluate both tasks without further updates:

| Allocation | Current A probe MSE | Dormant B probe MSE |
|---|---:|---:|
| Fixed | .00942 | .01025 |
| V4-derived | .00942 | .01025 |
| Competence only | .00980 | 1.27060 |
| Round-robin | .02193 | 1.74406 |

Competence-only allocation can choose the B specialist to learn the changed A because that learner currently scores better on A. This improves the active task while damaging B. The recipient counts show this reassignment, and the independent B probe measures the damage. For example, environment 101 / algorithm seed 201 sends 190 of the first changed-A block's 200 updates to the previous B specialist. The exact counts for every run are retained in `block_allocations.csv`.

V4's commitment term keeps the established task ownership through this change. This is useful **functional specialization**, established by parameter trajectories and cross-task prediction tests rather than affinity entropy. Fixed ownership provides precisely the same protection with less mechanism.

By the final block, mean served two-task MSE is .00982 for fixed/V4, .03629 for competence, and .88907 for round-robin in the changed condition. The final best one-to-one assignment of learners to current tasks has analytical risk .01012 for fixed/V4, .03247 for competence, and .83050 for round-robin. Those oracle-assigned risks are offline diagnostics, not deployable serving results.

## What this does and does not establish

**Framework behavior:** expected checks succeed. Fixed allocation preserves dormant weights exactly; round-robin produces interference; task change affects only the intended blocks; evaluation cannot perturb training; causal serving is separately tested; all budgets match; the indexed-monolith equivalence holds.

**Beyond capacity:** the four primary arms all have the same two vectors and parameter count. Their differences therefore are not caused by extra trainable capacity. Allocation matters. However, the only supplementary monolith is a task-indexed parameter bank, not a genuinely shared neural model. This does not settle the broader population-versus-shared-monolith question.

**Beyond equally informed fixed assignment:** no. With supplied task labels and one homogeneous learner per task, the good assignment is trivial. V4 discovers/preserves a solution that fixed assignment already supplies. Matching fixed performance is not an incremental contribution over that baseline.

**Beyond competence-only allocation:** in the changed-return condition, yes within these six runs: V4/fixed preserve B while competence-only often repurposes it. The paired competence-minus-fixed increase in mean pre-update MSE is .07924, positive in all three environment means. This is a pilot mechanism observation, not a population-level superiority claim.

**Remaining confounds and limits:** only three environments; two algorithm seeds; zero initialization; low dimension; Gaussian features; large task separation; exact labels; no task transfer objective; no method bandit; no scarce number of learners relative to tasks; fixed probe sets; one quality transform, lambda and learning rate; no shared neural monolith; no latent-state inference or control. Algorithm seeds are paired, but learner-index symmetry makes serving-tie outcomes important. These restrictions are recorded rather than hidden through a larger number of time points.

## Resources and verification

The 60 completed runs used 60,000 SGD updates. Per run: 16 trainable weights, 8,000 gradient examples, 16,000 pre-update learner-example predictions, 8,000 post-update quality predictions and 46,080 independent evaluation predictions. Persistent numerical state is 224 bytes; stored streams/traces and interpreter memory are extra.

On the local Apple M2 / 16-GB Mac, two one-thread CPU workers took 1.63 seconds of runner wall time and 2.84 summed worker CPU-seconds. Mean measured per-run wall time was .0481 seconds, including stream construction, probe work and serialization. Maximum observed worker process-lifetime RSS was 48,054,272 bytes (about 45.8 MiB). These times exclude setup, dependency installation, review, tests and figure generation; they are not a benchmark for future neural workloads.

Validation: 60 complete unique runs, 48 primary, 12 supplementary, 1,800 checkpoint-event records, 180 zero-shot return events, finite full traces, exact update budgets, shared stream hashes and exact monolith/fixed equality. Test result: **69 passed**. A first test invocation encountered upstream coverage-plugin addopts; using Reviewer 2's isolated pytest configuration resolved the environment issue without modifying upstream configuration.

## Finish condition and next action

This approved stage is finished when the reports, locked specification, correction ledger, tests, complete 60-run data, tables, figures and rerun commands are present and source integrity checks pass. It does not require a positive GAUSE result.

The scientific decision is to proceed, if separately authorized, to a small neural go/no-go where learner/task assignment is genuinely nontrivial. Investigate M2 (competence versus learning usefulness) and M4 (protection versus lock-in) first. M1 was not exercised here. Test M5 triggers equally on baselines if drift requires them; account for actual recipient updates before M3 sharing. Do not start the full M1–M6 sweep or a pendulum/control extension on the strength of this pilot.
