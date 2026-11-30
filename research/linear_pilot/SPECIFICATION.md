# Corrected allocation reference: `linear_allocation_v1`

Status: implemented and executed on 2026-11-29. This is the approved linear verification substrate, **not a new GAUSE version and not a reproduction of the original neural results**. The machine-readable configuration and source snapshot were locked before the comparative runs in `results/pilot_v1/protocol_lock.json`. No comparative tuning followed the results. This explanatory document was written after execution and must not be described as an independently timestamped preregistration.

## Historical reference and scope

The historical retention family is frozen at upstream commit `68882617cebdcf480d1320eb6bc227961e9f2b9c`:

- `experiments/exp_nonstationary_capacity.py`: tabular continual learning, thresholded Beta updates, capacity slots, commitment score, quality-weighted EG, default lambda 1.5.
- `experiments/exp_function_approx_cl.py`: neural continual learning, training-accuracy competence, one selected expert trained for a block, post-training quality-weighted EG, lambda 0.5. This is the direct conceptual parent of the **linear** allocation rule here.

Both files remain byte-for-byte unchanged. Reviewer 2's `mechlab/` port and its results also remain unchanged. The new implementation lives under `research/linear_pilot/` and reuses the audited historical eta helper and log-sum-exp from `mechlab.engine`.

There is no method-selection posterior in this linear experiment. Every learner has exactly one prediction function. Consequently it tests allocation, interference and retention, **not M1**. Omitting M1 is an explicit scope decision, not a claim that the historical Beta/TS defects have been repaired everywhere.

## Objects, data and task sequence

There are two learners, indexed by i in {0,1}. Learner i has weights theta_i in R^8 and predicts x^T theta_i. All weights start at zero. The full population has 16 trainable scalars, stored in float64.

At round t the true task label r_t is supplied to every arm before prediction. Labels follow A, B, A, B, A, with 200 rounds per block, for 1,000 rounds. Each round supplies a minibatch X_t in R^(8 by 8), whose rows are independent x ~ N(0,I_8/8), and targets

\[
y = x^T w_r + \epsilon,\qquad \epsilon\sim N(0,0.1^2).
\]

The fixed target vectors w_A and w_B have norm sqrt(8), obtained by normalizing independent Gaussian draws. In the changed condition, A switches at the start of its first return (round index 400) to w_A', a normalized vector orthogonal to w_A. A stays at this new target on its next return. B never changes. The unchanged condition keeps w_A throughout.

Target construction, input arrays, noise arrays, post-update quality probes and evaluation probes have distinct RNG components. The two conditions share all raw draws; only the intended A targets change. Algorithm choices and evaluation frequency cannot change the stream.

Environment seeds: 101, 102, 103. Algorithm seeds: 201, 202. Separate-development seed: 9001, used only to verify the learning rate. Seed zero is valid and tested.

## Information contract and order of operations

Each round uses this order, identically for all arms:

1. Observe task label and input minibatch. Choose the serving learner using only previous observations; form both learners' predictions.
2. Reveal the targets. Record the serving learner's **pre-update** mean squared error. Make both pre-update learner losses available to the allocator and serving estimator.
3. Choose exactly one training recipient. A training allocator may use the just-revealed targets; the prediction already scored in step 2 may not.
4. Take exactly one SGD update on that recipient, using the same eight training examples and the fixed learning rate.
5. Score the updated recipient on a separate eight-example quality minibatch, drawn from the current task. Every arm computes this probe. Only the V4-derived arm uses it to update affinity; none may use it as an extra SGD update.
6. Update the common serving EMA using the **pre-update** losses from step 2. Continue to the next round.

Independent evaluation probes are read-only. Their inputs, targets, true generating vectors and losses are unavailable to the allocator, SGD and serving estimator. Evaluation ties use a separate counter-based stream. Turning probes off leaves training traces exactly unchanged.

This is full supervised feedback about both learners' current prediction losses. It is not a bandit-feedback experiment, autonomous regime inference, or deployment with unobserved targets.

## Common causal prediction serving

Let h_(i,r) be the EMA of pre-update loss for learner i on regime r, initialized to 1.01. Before seeing the current targets, select

\[
j_t=\operatorname*{argmin}_i h_{i,r_t}.
\]

Exact ties are broken by a seeded uniform draw. A uniform draw is pre-generated for every round, even when it is not needed; branch choices cannot change later random draws. Serving uses the same seed stream and same rule in all arms.

Once the targets have been revealed, compute for each learner

\[
\ell_{i,t}=\frac{1}{8}\lVert X_t\theta_{i,t}-y_t\rVert_2^2,
\qquad L_t=\ell_{j_t,t}.
\]

Only after recording L_t does the implementation train. At the end of the round,

\[
h_{i,r_t}\leftarrow0.8h_{i,r_t}+0.2\ell_{i,t}.
\]

Other regimes' EMA entries are unchanged. The serving estimator therefore has a one-observation lag relative to freshly trained weights, intentionally shared by every arm. The function that selects and forms predictions does not accept a target argument.

## Training quality and allocation: M2 and M3

Define the fixed public scale s_0=1.01. It comes from the generator: since ||w||^2=8 and Cov(x)=I/8, Var(x^T w)=1; adding noise variance .01 gives the initial zero-predictor risk 1.01. It is not estimated from future or test losses.

Convert observed loss into a bounded continuous quality:

\[
q_{i,t}=\frac{1}{1+\ell_{i,t}/s_0}.
\]

Quality is in (0,1] for finite nonnegative loss. Lower error means higher quality. There is no success threshold or per-round min/max normalization.

The four primary allocations are:

| Arm | Training recipient | Affinity update |
|---|---|---|
| `fixed` | A to learner 0; B to learner 1 | Off |
| `round_robin` | t modulo 2, independent of label and outcome | Off |
| `competence` | Argmax of current pre-update quality q | Off |
| `v4_derived` | Argmax of the commitment score below | Quality-weighted EG |

All have one winner and one SGD update. With affinity alpha_(i,r), define

\[
c_{i,t}=\max_s\alpha_{i,s}-\alpha_{i,r_t},\qquad
S_{i,t}=q_{i,t}+0.5\alpha_{i,r_t}-0.5c_{i,t}.
\]

The V4-derived winner is argmax_i S_(i,t), with separately seeded exact-tie breaking. Equivalently the score is q + alpha_current - .5 max(alpha_row); the commitment term can discourage training a learner on a different niche even when that learner is currently slightly more competent.

For the selected learner i, the minibatch gradient follows directly from squared loss:

\[
\ell_i=\frac{1}{8}(X\theta_i-y)^T(X\theta_i-y),\quad
\nabla_{\theta_i}\ell_i=\frac{2}{8}X^T(X\theta_i-y),\quad
\theta_i^+=\theta_i-0.1\nabla_{\theta_i}\ell_i.
\]

X is 8 by 8, the residual is length 8, and the gradient is length 8. No other learner changes. Training reuses the pre-update predictions when forming the residual; it does not make an uncounted second forward pass on X.

The candidate learning rate .1 was fixed before comparing arms. On development seed 9001, a single learner trained on A for 200 rounds had expected risk 1.01 initially and 0.01021648 finally; maximum risk was 1.01. The predeclared check was finite risk, maximum below 2.02, and final below .05. No learning-rate search used pilot outcomes.

## Affinity: M4

Initialize each affinity row by .5 + .05 U(0,1), then normalize the row. Store log affinities b_(i,r)=log(alpha_(i,r)). Only the V4-derived winner's row changes.

After SGD, compute the winner's independent quality-probe loss and apply the same loss-to-quality map to obtain q_i^+. For eta=.3 (the CL rescaling at R=2),

\[
\widetilde b_{i,r}=b_{i,r}+\eta q_i^+\mathbf 1[r=r_t],\qquad
b_{i,r}^+=\widetilde b_{i,r}-\operatorname{LSE}(\widetilde b_i).
\]

Log-sum-exp is evaluated as m + log(sum_r exp(b_r-m)), where m is the largest coordinate. This avoids overflow and preserves finite stored log odds even when converting a tiny probability to float64 would round it to zero. No entropy floor, fixed-share mixing, decay or reset is added.

To see what this update means, write it in probability form:

\[
\alpha_{i,r}^+=\frac{\alpha_{i,r}\exp(\eta q_i^+\mathbf1[r=r_t])}{Z}.
\]

For another regime s, the same normalizer cancels in the ratio:

\[
\frac{\alpha_{i,r_t}^+}{\alpha_{i,s}^+}
=\frac{\alpha_{i,r_t}}{\alpha_{i,s}}\exp(\eta q_i^+),\qquad
\log\frac{\alpha_{i,r_t}^+}{\alpha_{i,s}^+}
=\log\frac{\alpha_{i,r_t}}{\alpha_{i,s}}+\eta q_i^+.
\]

Thus EG accumulates evidence about **assigned wins weighted by quality**. It does not prove that the learner is uniquely useful on that task. High affinity concentration alone is not functional specialization, calibrated uncertainty, or a regret guarantee for the whole system.

## Mechanisms deliberately held fixed or absent

| Component | This reference |
|---|---|
| M0 memory | Two persistent weight vectors, no slots, eviction, replay or artificial reset |
| M1 method selection | Absent: one fixed linear predictor per learner |
| M2 winner/recipient selection | Four explicitly named choices above |
| M3 amount of learning | One entire minibatch SGD update to one recipient |
| M4 affinity | Off or quality-weighted EG, depending on the named arm |
| M5 adaptation trigger | Off; drift is handled through ordinary SGD on the selected learner |
| Regime inference | Absent; labels supplied equally to all arms |
| Prediction serving | Common historical-loss EMA, independent of affinity |

This separation prevents crediting GAUSE for a different serving rule, more updates, extra outcome access, or an M5 reset that baselines lack.

## Supplementary monolith and resource accounting

The 12 additional `monolith_indexed` runs use one 2-by-8 parameter tensor, with A updating row 0 and B row 1. The common causal selector still chooses which row supplies the prediction. This is a task-indexed monolith with the same selector, mathematically equivalent to the fixed population. It is implemented through the same path deliberately, and every resulting trace must be bitwise identical to `fixed`.

This is an equivalence/resource control, not an independent architecture benchmark. It has **no shared hidden parameters across task rows**. It cannot answer whether a conventional shared neural network is better or worse; that is explicitly deferred.

Per run, every arm has the same allowances and performs the following work:

| Resource | Value |
|---|---:|
| Trainable scalars | 16 |
| Parameter bytes, float64 | 128 |
| Persistent numeric state including EMA, affinity reserve and counters | 224 bytes |
| Training rounds / SGD updates | 1,000 / 1,000 |
| Examples used for gradients | 8,000 |
| Pre-update learner-example predictions | 16,000 |
| Post-update quality learner-example predictions | 8,000 |
| Independent evaluation learner-example predictions | 46,080 |

Each baseline reserves the same affinity-state array but does not update it. Affinity arithmetic is genuine additional V4 overhead, reported through measured CPU time rather than falsely equated with other arms. Python objects, pre-generated streams, two tie-uniform arrays and stored diagnostics also use RAM; 224 bytes is **not** total process memory. Worker peak RSS measures the entire process and is a process-lifetime peak. Equal evaluation and training budgets do not imply identical elapsed times.

## Metrics, checkpoints and inference limits

- Primary: mean L_t and cumulative sum_t L_t. Each L_t is a minibatch MSE; the cumulative sum is over 1,000 minibatches, not a raw sum over 8,000 individual samples.
- At the start of every block and after 1, 5, 20, 50 and 200 updates, freeze the model and evaluate all learners on 256 independent examples for old A, B and changed A. These three probe sets are fixed within an environment and reused across checkpoints.
- Return events are blocks 2, 3 and 4 (zero based). Update count 0 is zero-shot; counts 1/5/20/50 measure recovery after that many **global single-recipient SGD updates on the returning task**, not that many updates to each learner.
- Report served performance on both current tasks, all learner-by-target probe losses, and all learner-by-target analytical risks. For a fixed theta, the exact generator risk is .01 + ||theta-w_r||^2/8. It follows because x has zero mean and covariance I/8, and independent zero-mean noise makes the cross term vanish.
- Store the old-A probe after drift to distinguish forgetting an old target from error on the new target. Preserving old A is not itself the objective after the target changes.
- Functional diagnostic: final minimum one-to-one learner/task assignment risk, plus full parameter and recipient trajectories. Affinity entropy alone is insufficient.

There are six runs per arm per condition but only three independent environments; two algorithm seeds are nested within each environment. Report all runs, the three environment means and paired differences. Do not treat 18 return events or 1,000 time points as independent replications. No confirmatory significance or superiority claim is made.

Code/config hashes, frozen source files, stream hashes, full per-round traces, read-only probe events and per-block resumable checkpoints accompany every result. Restart identity includes code, configuration and stream. A source change requires a new output directory. Replay verifies stored trace hashes before skipping completed runs.
