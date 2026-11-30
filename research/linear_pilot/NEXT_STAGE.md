# Proposed next stage: a small neural allocation go/no-go

**Recommendation:** test whether nontrivial assignment of learning work remains useful with genuine shared parameters. Include learner heterogeneity as an explicit controlled factor. Do not first run the entire original M1–M5 grid, create a GAUSE v5, or move directly to pendulum control.

This document is a proposal only. No neural experiment, paid job, cloud job or larger sweep was started.

## The question worth testing

The linear pilot shows that the commitment mechanism can protect an established specialist, while a known fixed map does the same job. A useful next experiment must therefore make “which tasks should share which learner?” a real decision. Merely replacing each linear vector with an MLP while retaining two identical learners and two known tasks would repeat much of the same trivial assignment problem.

Use **four labeled nonlinear regression tasks and two learners**. Sharing a learner across tasks is now unavoidable. Keep the labels public so that this stage isolates allocation; hide true task-family or capability information from all allocators. A later regime-inference experiment should be a separate question.

## Architecture with exactly matched trainable parameter totals

Let x have eight continuous features, and append a four-entry task one-hot vector to form z in R^12. Every method receives the same z. Use a one-hidden-layer network

\[
f(z)=v^T\phi(Wz+b),
\]

with **no output bias**. For hidden width h, W has 12h entries, b has h, and v has h, so

\[
P(h)=12h+h+h=14h.
\]

Two width-16 learners therefore have 2 × 224 = **448 trainable parameters**. A single width-32 monolith has **448 trainable parameters**. Use plain SGD without momentum so extra optimizer arrays do not create a hidden capacity difference.

The monolith's hidden input weights and output weights are shared across all four tasks. An update on B can alter its A prediction, even though task identity is supplied. It is not four disjoint task heads. Parameter count alone does not guarantee equal expressiveness, so report that architectural limitation rather than claiming identical hypothesis classes.

Two architecture conditions:

1. Homogeneous: both experts use tanh; the monolith has 32 tanh units.
2. Heterogeneous: one expert uses tanh and one ReLU; the monolith has 16 tanh plus 16 ReLU units in its single shared hidden layer. Counts remain 448, and both receive all input features. No exogenous skill reward or average-skill penalty is assigned to the monolith.

Actual learner/task competence must be measured, not assumed from activation names. If the heterogeneous pair does not exhibit stable capability differences on separate development tasks, record that result; do not label the test a successful capability-heterogeneity intervention.

## Tasks and schedule

Generate four nonlinear target functions from two families: smooth functions of random projections and piecewise-linear functions of random projections. Randomly permute family membership across the four public task labels for each environment seed. Normalize using separate development data, with a fixed noise level and no normalization based on evaluation outcomes. Give the learner only x and the task label, never the family identity or generating weights.

Use a recurring sequence A → B → C → D → A → B → C → D → A, with 100 updates per block, batch size 16. In the drift condition, change A at its first return, keeping that changed target for later returns. Preserve an unchanged-return condition and paired raw input/noise draws. Fix generator equations, normalization constants and change magnitude before comparative runs; a preflight must verify learnability and actual interference, without optimizing GAUSE performance.

The generated functions are a controlled scientific test, not robot data or a world model. No real robot, image dataset or GPU is needed for this proposed scale.

## Five arms and a bounded run count

| Arm | Purpose |
|---|---|
| Balanced first-fit/fixed map | Simple label-informed baseline, two tasks assigned to each learner |
| Development-selected fixed map | Strong static competitor, selected from the six labeled balanced assignments using separate development streams |
| Competence-only allocation | Does current performance suffice? |
| Locked V4-derived allocation | Does affinity/commitment improve allocation? |
| Shared 448-parameter monolith | Is the expert population needed at equal total trainable capacity? |

Use 3 fresh environment seeds × 2 initialization seeds × 2 return conditions × 2 architecture conditions × 5 arms = **120 small runs**. The strong fixed map must be selected without seeing reporting seeds. Its development-selection work is additional and must be reported; permit the same maximum development budget to the competing allocation rules. Include the untuned fixed map so static-selection effort is transparent.

The development-selected map cannot know the fresh environment's hidden family permutation; it tests whether a reusable static choice suffices. Also report all six maps on **development only** and a clearly labeled offline task-capability diagnostic, so an arbitrary poor fixed ordering is not mistaken for a competition breakthrough. Do not select the best map on reporting outcomes and then call it a deployable baseline.

## Information and resource controls

- Keep the current pre-update serving order and independent probes. For populations, use the same past-loss EMA server across arms. The monolith has a single causal prediction from z, without current-target access.
- Give every population arm both learner losses, identical minibatches, the same quality-probe access and one recipient update per round. No extra replay, resets, labels or winner-dependent data sampling.
- Match total trainable weights and the maximum allowed routing-state bytes. Record actual routing-state usage rather than hiding it in a parameter total.
- Match gradient-example and update allowances; record actual forward/backward arithmetic and wall/CPU time. A width-32 monolith's one gradient update costs more than updating one width-16 expert. **Equal parameter counts and one update are not exactly equal FLOPs.** Use fixed versus competitive populations as the primary compute-controlled allocation comparison. Treat the monolith as the capacity control, and report compute differences explicitly. If a later claim concerns compute efficiency, add a separately specified operation-budget analysis instead of silently halving one method's data.
- Use a fixed quality scale derived from development data. Any loss normalization, learning-rate selection or gate parameter must be frozen before report-seed runs.

## Preflight and go/no-go criteria

First run single-task and A-then-B development checks. Verify that every architecture can learn the intended targets at the chosen budget and that B updates can measurably harm previously learned A through shared parameters. Track both positive transfer and interference. If the task is unlearnable, or no meaningful interference occurs, stop and repair the **test specification**, documenting the change before any comparative reporting runs. Do not tune the task until GAUSE wins.

Profile one complete representative run on the local CPU before launching the grid. Multiply measured CPU time by the planned run count plus the explicit development budget. Suggested ceiling: two CPU-hours for this go/no-go stage. If the estimate exceeds the ceiling, reduce the predeclared block length or run count transparently before execution. This is a proposed budget ceiling, not a measured runtime prediction. There is no reason yet to rent a GPU or move to Colab.

Proceed to focused mechanism work only if all of the following are observed:

1. Competitive allocation improves pre-update loss over both simple fixed assignment and competence-only allocation by a practically relevant margin, provisionally at least 10%, in the nontrivial-assignment condition. Show each environment's paired outcome; do not turn three environments into a strong significance claim.
2. The result is not explained by weaker serving, an unlucky fixed ordering, unmatched adaptation, extra training work or a capability handicap imposed on the monolith.
3. Functional diagnostics identify a mechanism: more suitable task grouping, less destructive cross-task updating, better recovery, or useful transfer. Affinity entropy alone does not qualify.
4. Unchanged-return protection is not sacrificed merely to obtain drift recovery. Flag any environment with more than 10% harm on the protected metric.

If V4 only matches a good fixed map, the next contribution should explain when simple assignment suffices. If it beats competence but loses to a simple static or online assignment baseline, keep the simpler explanation. If gains occur only in the heterogeneous condition, narrow the research claim to capability-aware allocation; do not generalize it to all populations. If all arms are equivalent or the monolith wins, stop extensive GAUSE renovation and preserve that negative result.

## Which mechanisms come next if the gate passes?

Prioritize **M2** (current competence versus useful learning assignment) and **M4** (commitment protection versus lock-in). Test a small number of interpretable ablations rather than the full grid. Add **M5** only with the same trigger/response available to simple baselines. Defer **M3** sharing until actual operation budgets and transfer are defined. **M1** requires a real method-selection task and a corrected observation model; it is not exercised by these fixed-architecture regressors.

A later world-model/control extension becomes justified when allocation improves learned dynamics or control-relevant error under recurring modes, with a matched shared model and causal serving. The present pilot alone is insufficient to claim that connection experimentally.
