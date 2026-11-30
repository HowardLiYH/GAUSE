# Reconciliation of the two GAUSE reviews

**Decision:** accept Reviewer 2's broad diagnosis, preserve its pilot as exploratory tabular evidence, and prioritize a small neural allocation go/no-go over the original comprehensive M1–M5 sweep. The approved linear verification pilot has now been completed separately. It finds functional specialization, but no learning advantage over fixed task assignment.

This report audits the supplied narrative and bundle, rather than assuming an unseen review document is correct. The earlier independent audit remains in the sibling `GAUSE-mechanism-review-2026-11-29/audit/` directory and is also preserved in the [published research archive](../initial_review/README.md). Historical GAUSE and Reviewer 2's raw results have not been edited.

## Provenance and verification performed

| Object | Pinned identity |
|---|---|
| Historical upstream | `68882617cebdcf480d1320eb6bc227961e9f2b9c` |
| Supplied bundle branch | `research/mechanism-investigation` |
| Bundle tip | `98c2abf728a2468104e27daaa73fb9a189d1ee01` |
| Isolated local branch for this work | `codex/reconciled-pilot` |
| New research implementation | `research/linear_pilot/` |

The bundle is valid and adds 24 files to the historical reference. It does not modify historical tracked files. It was imported into a separate clone, not merged into original main. No remote push was performed.

I inspected the environment, learner, engine, suites, runner, reports, tests, audits, protocol, configuration registry, manifests and raw result rows. Independent checks established:

- Exactly 14,560 unique records, with a complete 14-environment by 52-algorithm by 20-seed grid. Every run ID and configuration ID agrees with its reconstructed configuration; primary numeric fields are finite.
- The first 14,000 rows came from commit `0b0d1f03edb1406df6ce04c57f204619cdac755a`; the additional 560 staleness-control rows came from `5d21887...`. The 52-arm grid therefore contains two post-pilot control additions; it was not all chosen before observing results. Reviewer 2 documents this change.
- All 44 supplied tests pass locally, including the statistical historical-port reproduction test. That does not establish that the tested scientific definitions are appropriate.
- Twenty-four targeted reruns (E2, E6, E11; four arms; seeds 0 and 7) match all saved numeric metrics to the original six-significant-digit precision. The entire 14,560-run grid was not rerun.
- Independently aggregated paired comparisons recover the headline pattern. A separate 20,000-population-per-domain null simulation corroborates the high-SI null finding.
- The historical retention audit was rerun on the original implementation, using its fixed stream seed 0 and 20 algorithm seeds.

Evidence and reproducible scripts: `results/independent_verification.json`, `results/independent_T1.csv`, `results/historical_retention.json`, `results/reviewer_null_rerun.txt`, `results/reviewer_tests.txt`, and `verify_reviewer.py`.

## Claim-by-claim reconciliation

### 1. There is no single canonical complete GAUSE algorithm — agree

The conclusion was independently reached in the earlier audit. There is a common EG affinity component, but selection, learning, quality signals and serving differ. At least eight separate executable paths are readily identifiable: the core population; unified headline pipeline; method-specialization pipeline; tabular nonstationary experiment; function-approximation CL experiment; Split-CIFAR CL experiment; latent-regime experiment; and real-gas-data experiment. Counting variants is less important than recording the actual difference for each result.

Examples: core winning is reinforced as success 1 regardless of reward; the headline pipeline draws random Gaussian competence; tabular CL uses thresholded reward and capacity slots; neural CL uses measured training accuracy and SGD; latent-regime serving uses a winner selected after seeing outcomes. The paper's centered bonus and the CL commitment penalty are different scores. The same named project therefore cannot supply a single unqualified “GAUSE result.”

The lambda sensitivity reproduces as follows on the **historical fixed stream**, not on a universal task distribution:

| Lambda, specialized K=1 | Historical post-reactivation loss |
|---:|---:|
| 1.5 | .283 |
| .5 | .434 |
| .3 | .961 |
| 0 | .990 |

“The headline result reproduces at lambda 1.5, not at the other tested settings” is supported. “Retention is possible only at 1.5” is too strong: intermediate settings, other streams and neural learners were not exhaustively tested. The earlier proposed linear pilot intentionally uses the neural CL value .5 and labels itself a new substrate.

### 2. A random-winner null produces substantial SI — agree, with scope

Reviewer 2's original 3,000-single-learner simulation reproduces its reported domain-averaged SI **.663**. My independent joint-population simulation gives **.66097**, without competence scores or task learning. The small difference reflects the different finite Monte Carlo designs; the substantive finding agrees.

The reason is mathematical. For uniform initial affinity and unit EG, learner i's affinity after a history of assignments is

\[
\alpha_{i,r}=\frac{\exp(\eta W_{i,r})}{\sum_s\exp(\eta W_{i,s})},
\]

where W_(i,r) counts wins assigned to that learner in regime r. Random winner counts are uneven in a finite sample; nonuniform regime frequencies amplify this imbalance. Exponentiation converts these count differences into concentrated affinities. The index is SI_i = 1 - H(alpha_i)/log(R), with H(alpha_i) = -sum_r alpha_(i,r) log(alpha_(i,r)). It is zero for a uniform row and approaches one for a concentrated row. It detects this concentration even if the model learned nothing.

At lambda 0, the headline pipeline's independent identically distributed Gaussian competence draws give each learner equal probability of winning, independent of regime. Random-winner allocation therefore has the relevant winner-count distribution for that pipeline. This does **not** say that competition with genuinely learned, heterogeneous competence is always equivalent to random assignment.

For independent null replication, I drew counts for all learner/regime categories jointly from a multinomial with 500 draws and probabilities p_r/8. This preserves the dependence between learners' win counts. The Monte Carlo standard error describes the accuracy of the null simulation, not uncertainty in the README's estimate. I do not claim that .650 and .66097 are statistically identical without the original matching trial-level SI data and sampling definition.

The supported conclusion is that SI around this magnitude cannot, by itself, identify useful competition or functional specialization. This is stronger than merely recommending another SI plot.

### 3. The matched-slot monolith removes the headline retention advantage — agree for this experiment

The independent historical rerun gives:

| Historical arm | Total task slots | Post-reactivation loss, mean ± algorithm-seed SEM |
|---|---:|---:|
| One monolith, K=1 | 1 | 1.015 ± .008 |
| Six GAUSE learners, K=1 each | 6 | .283 ± .007 |
| One monolith, K=6 | 6 | .253 ± .001 |

The dramatic advantage over a one-slot monolith is explained by giving the population more total task-storage capacity. A population is not needed for this tabular retention result when one learner can hold all six regime tables. This supports the earlier audit's capacity concern.

However, “the retention gain is a memory gain” should remain a statement about this benchmark, not a theorem about every GAUSE architecture. These tabular slots have no shared function parameters. Equal slots also do not equal exact total RAM: agents, affinity tables, gates, per-slot method arrays and buffers add different overhead. These are post-update historical losses, not zero-shot neural retention measurements, and all 20 trials use one exogenous stream.

### 4. Limited advantage across 14 development environments — reproduced, exploratory

Independently recomputed bootstrap intervals give the same classification: **one favorable, nine unfavorable, four unresolved** comparisons for the fixed reference against the best of the three plain baselines. The favorable environment is recurring drift (E11). “Unresolved” is preferable to “tie”: an interval containing zero does not establish equivalence.

The chosen baseline is the best observed plain baseline in each environment; this is selection on the same data. The 52 settings and 14 environments also create multiplicity. These counts are descriptive screening evidence, not a confirmatory family of independent wins and losses. Reviewer 2's analysis script already acknowledges post-hoc selection; the short narrative should retain that qualification.

More importantly, its primary metric is evaluated **after** the current learner update. It is a post-update nominal mean-loss gap, not causal online prediction regret. This does not invalidate the arithmetic or the separate pre-update zero-shot probes. It changes the question answered by the headline pilot table.

### 5. Heterogeneous learners make assignment promising — agree as a hypothesis

| E6 comparison | Nominal post-update regret |
|---|---:|
| First-fit | .14827 |
| Fixed GAUSE reference | .13356 |
| Best same-M1 single-factor variant, `m4_eta_decay` | .09696 |
| Static oracle assignment | .03239 |

The independently bootstrapped paired difference for the selected variant versus first-fit is −.05131, with an unadjusted interval approximately [−.07655, −.02788]. The fixed reference's difference is −.01471, with interval [−.04043, +.01016]. Thus the strong positive number belongs to the **selected variant**, not the fixed reference.

E6 gives each learner/method pair an exogenous skill multiplier in [.5,1]. There is then a real choice about which learner should own a regime. This is a useful demonstration of an allocation opportunity. But the monolith is assigned the **average skill** across the population, while the population can choose a high-skill learner. Equal slots do not match feasible capabilities in that comparison. First-fit versus competition is the more interpretable E6 comparison because both possess the same heterogeneous learner bank.

The oracle uses true skills and a static Hungarian assignment based on time 0. It is an informative diagnostic in static E6, not an achievable baseline. Under drift, transfer or insufficient slots, it is not a general upper bound; unassigned regimes are filled by a fallback that does not enforce the same joint capacity constraint.

Recommendation: replace hand-imposed reward multipliers with measured, learned capabilities in a small neural test, while retaining homogeneous and strong fixed-assignment controls. Do not immediately claim heterogeneous GAUSE superiority.

### 6. Staleness gains transfer to simpler allocators — agree on the observed comparisons

| Environment | GAUSE with staleness | Matched simpler control | GAUSE minus control |
|---|---:|---:|---:|
| Abrupt drift | .06505 | First-fit .05956 | +.00549 |
| Gradual drift | .06000 | First-fit .05791 | +.00209 |
| Recurring drift | .05461 | Monolith .05659 | −.00198 |

The first difference has an independent unadjusted interval slightly above zero; the latter two include zero. The results give no persuasive competition-specific advantage once the same adaptation trigger is supplied to baselines. They justify treating M5 as a separate trigger-and-response mechanism.

“Fully transfers” is reasonable informal shorthand for these means, but not a demonstrated statistical equivalence claim across all conditions. The controls were added after the initial pilot, so this is a useful diagnostic follow-up, not independent confirmation.

## Additional implementation and interpretation issues

These are reasons to retain the old results with explicit semantics and to use a new engine for the linear pilot, rather than silently rewriting the bundle.

| Issue | Source / consequence | Disposition |
|---|---|---|
| Update precedes main scoring | `mechlab/engine.py`, allocation loop before final serving section | Corrected in new engine; old metric relabeled |
| Serving differs by algorithm | GAUSE uses affinity/own estimate, first-fit uses owner, random uses evidence, router uses gate | Common EMA in the new pilot |
| Outcome access differs | GAUSE sees N selected-method outcomes for allocation; plain baselines use one | New pilot exposes both learner losses to every arm; labels this full feedback |
| Evaluation counts incomplete | `evals` counts allocation-stage actions, excluding final serving and diagnostic probes | New ledger counts prediction examples, training examples and probes separately |
| Split weights are not update counts | `topk_split` updates two slot learners with weight .5 and reports summed weight 1 | Do not call this one physical learner update; no split arms in new pilot |
| RNG couples mechanisms | Algorithm config/name enters seed; one generator feeds initialization, selections and served method sampling | Separate component streams, common raw draws, probe-invariance tests in new pilot |
| Nominal mean differs from clipped expectation | `mean_loss=1-mean`, while actual reward is `clip(mean+noise,0,1)` | Old “expected regret” is a nominal gap, especially consequential at noise .3 |
| Transfer has supplied structure | E7/E12 give true `env.family` to learners | Treat as known-family transfer; not learned similarity or regime discovery |
| Reactivation window differs from prose | Post-reactivation mask uses early epoch positions, not necessarily first 15 occurrences of each returning regime | New pilot uses exact block-relative update counts |
| Paper configuration is only partial | `gause_paper` changes score/EG/start but retains threshold TS | Do not describe it as an exact implementation of paper Algorithm 1 |
| Gaussian TS label is approximate | Empirical mean and pseudo-count variance do not implement a fully specified conjugate Gaussian posterior | Audit before M1 claims; irrelevant to linear pilot, where M1 is absent |
| EXP3 probability accounting needs a dedicated test | Selection probabilities can differ from probabilities recomputed during updates after discount/transfer initialization | Defer EXP3 comparisons until the chosen action probability is carried into update |
| Resume identity omits code | Reviewer run IDs hash config/seed/version, not source; existing rows can be skipped across code changes | New run/checkpoint IDs include source hash and archive source bytes |

The shared-staleness baselines, seed-zero tests, immutable exogenous stream design, log-domain affinity, named mechanism configs and raw record retention are all useful infrastructure. They were reused where appropriate. A passing test of weighted updates does not repair the scientific mismatch between weighted updates and actual operations.

## Mathematical limits that remain important

1. Centering a bonus by subtracting lambda/R from every learner's score does not change the argmax. Adding a learner-dependent commitment penalty does change it.
2. Unit or quality-weighted EG yields a precise log-odds accumulation formula. It supplies neither a unique globally useful assignment nor a performance guarantee for the coupled learner/router system.
3. Protecting retention requires avoiding **harmful foreign updates**, not merely making assignment independent of reward. Shared-parameter neural models may have transfer as well as interference.
4. LRU survival depends on the sequence of distinct intervening labels, not generally an independent per-step Bernoulli hazard. Historical simplified survival expressions need their assumptions stated.
5. At lambda 1.5, affinity can overwhelm any bounded competence difference. This explains both protection and possible lock-in; it does not establish that this lambda is universally appropriate.
6. Log-domain state fixes irreversible numerical absorption without adding entropy regularization. Fixed-share mixing is a substantive algorithm change and should not be silently presented as a numerical fix.

## Resources and next decision

The supplied .23-second average tabular runtime and roughly six CPU-hour sweep estimate are plausible accounting for that implementation and hardware; they are not a measured runtime guarantee for this Mac or for neural experiments. Two concurrent cores can reduce wall time, but CPU-hours and wall-clock hours should remain separate. Setup, analysis and human review are additional costs.

The new 60-run linear experiment required **2.84 summed worker CPU-seconds and 1.63 wall-clock seconds for its runner invocation**, excluding dependency installation, review, tests, aggregation and first font-cache creation. It ran on the local M2 CPU with two workers and one numerical thread each. No cloud or GPU was needed.

The new pilot resolves a narrow question: competition can preserve an effective division of work under drift, but its learned parameters match simple fixed assignment here. It does not resolve the shared neural capacity question. The next useful stage is the bounded neural go/no-go in `../linear_pilot/NEXT_STAGE.md`; the larger mechanism sweeps remain unstarted.
