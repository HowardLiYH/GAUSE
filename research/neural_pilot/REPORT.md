# Neural go/no-go: completed results and decision

**Decision: do not proceed to the broad M1–M6 sweep or claim general GAUSE superiority.** The homogeneous condition provides a useful positive allocation signal, but fails the joint retention/adaptation gate and remains inconclusive. The heterogeneous condition provides negative screening evidence for the development-selected V4-derived rule against the stronger fixed baseline. Heterogeneity creates a real assignment opportunity, but does not automatically make GAUSE the best allocator.

All **144 reporting runs** completed, with six arms, both return conditions and both architecture conditions. The repository's combined tests pass **102/102**. The scientific preflight passed without changing the task generator. No cloud, GPU, world-model application or full mechanism sweep was started.

## What was actually compared

Four nonlinear regression tasks recur across nine 100-update blocks. Two neural learners share those tasks; a single monolith shares parameters across all tasks. Every arm has **448 trainable scalars**, the same 900 SGD opportunities and 14,400 gradient examples. All population arms use the same causal pre-update server and full supervised feedback. Independent frozen probes measure return performance and both useful transfer and destructive interference.

The added adaptive baseline solves a six-choice balanced assignment problem using observed-loss estimates plus a switching penalty. It receives no true family labels, future outcomes or diagnostic gradients. The [specification](SPECIFICATION.md) gives its objective and shows why a reassignment requires enough estimated improvement to pay the switching cost.

The following choices were selected on separate development streams before reporting:

| Architecture | Selected fixed map for A/B/C/D | V4 lambda | Matching switching cost |
|---|---|---:|---:|
| Homogeneous, tanh/tanh | 1 / 0 / 0 / 1 | 1.5 | .03 |
| Heterogeneous, tanh/ReLU | 0 / 1 / 1 / 0 | .125 | .10 |

Each tunable arm received six candidates. Both conditions were pooled for selection; there was no separate drift-specific tuning. The learning rate .1 was chosen by a common single-task preflight. The architecture conditions consequently differ in both activation structure and the independently selected allocation hyperparameters. Their difference is not an isolated causal estimate of “adding heterogeneity.”

## Preflight establishes that the intended problem exists

On three development environments, after 200 single-task updates, the mean MSE divided by the zero-predictor MSE was:

| Model | Smooth family | Piecewise-linear family |
|---|---:|---:|
| Tanh, width 16 | .110 | .095 |
| ReLU, width 16 | .378 | .029 |
| Tanh monolith, width 32 | .087 | .100 |
| Mixed monolith, width 32 | .119 | .031 |

All satisfy the predeclared learnability threshold of .70. The tanh learner was better on smooth tasks and the ReLU learner better on piecewise-linear tasks in **all three** preflight environments. This is measured complementary capability, rather than an imposed reward multiplier.

Training a shared monolith on a second, different-family task increased the first task's probe MSE by approximately 1.30–1.81 across the six architecture/environment checks, while the second task became well learned. Thus the shared parameters produce actual interference. These checks used evaluator-known task families to test the environment, not to guide any reporting allocator.

## Primary prediction results

Mean pre-update MSE; lower is better. Each cell averages two initializations within each of three environments.

| Allocation | Homogeneous, unchanged | Homogeneous, changed | Heterogeneous, unchanged | Heterogeneous, changed |
|---|---:|---:|---:|---:|
| Fixed balanced map | .39585 | .49312 | .44066 | .53817 |
| Development-selected fixed map | .33437 | .42123 | .34175 | .40723 |
| Competence only | .41785 | .52209 | .31804 | .40334 |
| V4-derived | **.26575** | **.37680** | .38220 | .45592 |
| Adaptive matching | .40196 | .49507 | .38112 | .49845 |
| Shared monolith | .35909 | .46643 | **.27867** | **.32884** |

![Cumulative pre-update errors](figures/prequential.png)

In the homogeneous condition, V4 improves mean error over the selected fixed map by **20.5% unchanged** and **10.5% changed**. It also improves on competence-only and adaptive matching in all three environments. This is a substantive signal beyond the linear pilot's learner-label tie effect.

However, the selected-fixed comparison is uneven. The paired V4-minus-fixed differences are:

| Condition | Env 1101 | Env 1102 | Env 1103 | Mean | Descriptive cluster interval |
|---|---:|---:|---:|---:|---|
| Homogeneous unchanged | −.00053 | +.02397 | −.22928 | −.06861 | [−.17972, +.01866] |
| Homogeneous changed | −.00855 | +.02759 | −.15234 | −.04443 | [−.12118, +.01976] |
| Heterogeneous unchanged | +.10413 | +.04309 | −.02585 | +.04046 | [−.01091, +.09090] |
| Heterogeneous changed | +.11714 | +.00301 | +.02592 | +.04869 | [+.00798, +.09737] |

These intervals enumerate resampling of only three environment clusters. They are descriptive and fragile; they are not confirmatory tests adjusted for multiple comparisons.

The homogeneous benefit against selected fixed is driven largely by environment 1103, whose family grouping differs from the grouping favored by that reusable static map. Reporting family patterns were [0,1,1,0], [1,0,0,1] and [1,0,1,0]. The static map groups families correctly in the first two environments and mixes them in the third. V4's ability to discover a new grouping is a plausible useful mechanism, but the result does not establish a broad advantage over a good assignment within every environment.

In the heterogeneous condition, V4 is **11.8% and 12.0% worse** than the selected fixed baseline. It is also worse than competence-only in mean prediction loss. It beats matching by 8.5% when A changes, below the 10% screening threshold, and is essentially level with matching in the unchanged aggregate. The mixed shared monolith has the lowest online prediction error here, despite poor dormant-task retention discussed below.

## Retention and adaptation must be read together

The primary score is accumulated mainly while the active task is being trained. A model can recover quickly when a task returns while retaining little of other tasks. That is why online MSE alone is insufficient.

After the first changed-A block, mean served probe loss on dormant B/C/D is:

| Architecture | Selected fixed | V4-derived | Matching | Shared monolith |
|---|---:|---:|---:|---:|
| Homogeneous | .82058 | **1.03386** | .94353 | 1.36803 |
| Heterogeneous | .89691 | **1.35303** | .79298 | 2.02501 |

V4's dormant-task score is 26.0% worse than selected fixed in the homogeneous condition and 50.9% worse in the heterogeneous condition. The predefined environment-wise protection limits are exceeded in both. Its improved homogeneous cumulative prediction score therefore does **not** pass the joint go criterion.

Across all unchanged-target returns in changed-A runs, V4's average return loss is .83843 versus .95147 for selected fixed in the homogeneous case, but 1.45759 versus 1.16534 in the heterogeneous case. These aggregate return averages and the immediate post-A dormant probe answer different questions; both are retained. A lower average must not hide a severe loss at a particular transition.

The complete 0/1/5/20/50/100-update recovery curves are in the frozen event table and [recovery figure](figures/recovery.png). Original-A and changed-A probe matrices are stored separately, so surprise at a newly changed target is not mislabeled as forgetting the old target.

## Which mechanism observations are supported?

**Related-task grouping can emerge.** In unchanged homogeneous runs, V4 ends with both same-family pairs coassigned and different families separated in all six runs. The selected fixed map has correct grouping in two environments out of three. V4 also makes far fewer recipient switches than competence-only: about 4.5 versus 98.3 per unchanged homogeneous run. These are functional assignment measurements, not affinity entropy alone.

**Correct final grouping does not guarantee good cumulative learning.** In unchanged heterogeneous runs, V4 also ends with family-separated groups, yet loses on cumulative prediction error to selected fixed and competence-only. The route taken to the final grouping, model capabilities and early learning costs matter. Under changed A, its final grouping becomes less stable and its recipient switches rise to about 42 per run. After A's direction rotates, sharing its function family no longer means sharing its original projection direction; family grouping is a coarse diagnostic, not an oracle compatibility rule.

**The adaptive baseline uses its flexibility conservatively.** Matching changes its declared map about 1.83 task entries per reporting run on average, mostly while new tasks are being encountered. Actual recipient reassignment after a task has been learned is rare: zero in the homogeneous aggregate, about .33 per heterogeneous run. Thus it discovers some assignments and protects them, but does not solve the exploration or stale-compatibility problem. Its poor homogeneous score is not a certificate that all simple adaptive baselines are weak. Its selected thresholds are preserved rather than retuned on reporting outcomes.

**There is both useful transfer and damage.** For unchanged homogeneous runs, the sum of positive local loss changes on seen dormant tasks is about 10.98 for V4 versus 21.15 for selected fixed. Under changed A this rises to 35.24 for V4 versus 28.31 for selected fixed. Negative local changes, indicating beneficial transfer on the same frozen probes, also occur frequently. These sums are diagnostic path measures, not units of final regret or independent repeated observations.

**Gradient evidence is supportive but not a proof of the whole trajectory.** Same-family gradients are more positively aligned on average than different-family gradients. Across the recorded block-end pairs, approximately 21% of same-family and 38% of different-family cosines are negative. The averages for different-family pairs are nevertheless positive. We therefore do not claim that every cross-family update is destructive. The local first-order relation Delta ell_s approximately equals −learning_rate times g_s^T g_r is useful intuition, but finite steps, sampled training gradients and nonlinear curvature also matter. Actual before/after probe losses are the direct diagnostic evidence.

**The data does not show prolonged V4 competence-mismatch lock-in.** Its mean longest within-block mismatch streak is roughly 2–6 rounds across conditions under the specified .1 diagnostic-loss gap, rather than hundreds of rounds. This proxy cannot determine whether training the currently less competent model was a bad system decision. Avoid attributing the observed failures to a particular long-term lock-in mechanism without a dedicated ablation.

**Serving ties do not explain the main result.** Replacing each exact tie's realized error with the uniform-tie expected error leaves the selected-fixed comparisons almost unchanged: homogeneous differences become −.06895 and −.04477, heterogeneous differences +.04073 and +.04896. Pure physical learner-array permutations preserve predictions and updates in the unit tests through persistent identity-based initialization and tie handling.

### Post-hoc decomposition: serving staleness versus unavailable capability

Although every population uses the same causal EMA server, different training histories can leave that server with stale estimates. To distinguish this from lost model capability, an offline diagnostic chooses the best currently available learner for each dormant task using its held-out loss. This is **not** a deployed baseline or extra information supplied to an allocator.

After changed A, in the heterogeneous setting:

| Quantity | Selected fixed | V4-derived |
|---|---:|---:|
| Actually served B/C/D MSE | .89691 | 1.35303 |
| Best available learner per task, offline | .81295 | .96664 |
| Serving gap | .08396 | .38639 |

About .30243 of the .45612 served-loss difference is attributable to the difference in this offline serving gap, with .15369 remaining in best-available capability. Thus the entire served retention deficit should not be called destroyed knowledge. In the homogeneous setting, most of the corresponding gap remains even with offline best-learner selection (.99256 versus .80235), indicating a stronger model-capability component. This diagnostic was added after observing the retention result and does not alter the locked go/no-go criteria.

## Predefined screening outcome

- **Homogeneous: inconclusive.** Every primary mean-improvement gate passes, but protection gates fail and the selected-fixed improvement is concentrated in one environment. There is a real signal worth a narrow follow-up, not a demonstrated joint advantage.
- **Heterogeneous: negative screening evidence for this selected rule.** It exceeds the 10% harm threshold against selected fixed, with harm in at least two environments, and fails protection. This is not a theorem against every heterogeneous allocation method or every GAUSE hyperparameter.
- **No broad go decision.** Neither architecture satisfies the complete benefit-and-protection requirement. No criterion was relaxed after results were seen.

## Verification, resources and limitations

All 144 reporting records, 7,776 frozen events, full per-round traces and source/config locks are present. Checks verify file hashes, shared stream identities, finite valid values, 448 parameters and 900 updates for every run, exact pre-update scoring and normalized affinity rows. Tests cover gradients, true shared-parameter effects, seed zero, label permutations, diagnostic noninterference, target-free serving, matching hysteresis/capacity, exact resume and dormant-task eligibility. **102 tests pass**: 44 Reviewer 2 tests, 25 linear-pilot tests and 33 neural tests.

Logged preflight, retained preliminary profiling/development, final profiling/development and reporting work consumed **187.94 CPU-seconds (3.13 CPU-minutes)**. Reporting alone consumed 140.11 worker CPU-seconds and 80.35 wall-clock seconds on two one-thread workers. Tests, figure generation, parent-process overhead and file publication are separate from those experimental timings; they did not threaten the two-CPU-hour ceiling. Peak observed worker RSS was 70,123,520 bytes, about 66.9 MiB. Model state is only 3,888 bytes for populations and 3,880 for the monolith; these numbers do not include interpreter/stream/diagnostic memory.

Per population run, learning forward multiplication count is 8,985,600 and the backward multiplication proxy 3,225,600. Monolith values are 11,980,800 and 6,451,200. The monolith nevertheless runs slightly faster in this small NumPy implementation (about .875 CPU seconds versus .97–1.03 for population arms), reflecting dispatch and diagnostic overhead rather than fewer model operations. There were no clipped V4, selected-fixed, competence or matching updates; fixed had six clipped updates and monolith seven across their respective 24 reporting runs.

Limitations: three reporting environments; two initializations; two correlated synthetic families; fixed order and block length; supplied labels; one network width; no replay; static family definitions despite projection drift; finite reused probes; separately tuned lambdas by architecture; a wider monolith has a different functional class and per-update arithmetic; the static map is selected globally rather than per new environment; matching can inherit stale estimates and lacks deliberate exploration. These limit generalization and mechanism attribution. M1 is absent, M3 is fixed, and M5-specific triggers were not tested.

## Recommended next research step

Prioritize **M2: useful learning assignment under interference**, with causal-serving diagnostics alongside it. Reconsider the broad claim that GAUSE is generally advantageous whenever learners are heterogeneous. The homogeneous grouping signal gives a more specific question: does GAUSE add value after it has discovered a useful static grouping, and can that benefit survive task change without sacrificing dormant tasks?

Proposed narrow follow-up, **not executed**: six fresh environments, two initializations, both return conditions and four arms, totaling 96 homogeneous runs. Keep V4 lambda 1.5, selected-fixed and matching settings locked. Add a control that follows V4 exactly through the first A/B/C/D cycle and then freezes the learned task-to-learner map. This separates discovering a grouping from continuing to adapt assignment. Retain all retention, transfer and serving-gap measurements, with no new generator or hyperparameter tuning on those fresh environments.

If that follow-up confirms a joint benefit, isolate **M4** next through a small affinity ablation. If the benefit disappears after conditioning on the learned map, retain the simpler assignment explanation. If serving staleness dominates, study the causal serving estimator before attributing gains or failures to EG. There is no evidence here to prioritize M1, a broad M5 search, a GAUSE v5 release or a downstream world-model/control application.
