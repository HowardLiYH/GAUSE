# Targeted M2: quality-gated competition

The quality gate repairs a concrete selection defect and improves task grouping, but **does not pass the predefined joint performance-and-retention screen**. It does not establish a reliable advantage over adaptive matching. This is a completed, bounded mechanism investigation, not a GAUSE v5 release.

All 96 reporting trajectories completed. The mathematical analysis and offline decomposition preceded implementation; the protocol, scientific sources and seed selection were locked before reporting. Previous work at `51f759a5b5db2d8ec6be2298b0ec9a08e83f0bfb` is preserved byte for byte.

## What was tested

Four arms share the exact same 100-update A-training history, then branch immediately before B: original V4-derived GAUSE, gated GAUSE with fixed delta=.05, competence-only, and adaptive balanced matching. The common prefix deliberately trains persistent learner 0 on A, with the original affinity update. Matching starts from the predefined balanced map (0,1,0,1); hidden family labels do not choose its map. These are **conditional comparisons after controlled A training**, not complete comparisons of unrestricted algorithms from initialization.

The six fresh environments are 14001/14003 (AB|CD), 14004/14005 (AC|BD), and 14002/14007 (AD|BC); initializations are 4401/4402. Seeds were selected using family metadata alone. Two conditions use A/B/C/D/A/B/C/D/A; in one, A changes at its first return. Each arm has two homogeneous width-16 tanh networks, 448 parameters, one actual SGD update per round, and 900 rounds. Original and gated GAUSE retain lambda=1.5, the same EG affinity update, learning rate .1, causal EMA server, generator, batches and feedback. Matching retains switch cost .03. No hyperparameter was tuned.

The [locked protocol](PROTOCOL.md) contains all design and decision rules. This is still synthetic, supervised learning with task labels given, not latent task inference, a world model, or a control experiment.

## Mathematical diagnosis

The precise mistake is treating a history of specialization as evidence that learning a new task will be harmful. That can block a specialist even when it is already the best predictor for the new task.

Let alpha_i be learner i's affinity vector over R niches. On current niche r, write a_i=alpha_(i,r), m_i=max_s alpha_(i,s), and let q_i be its measured quality. The score is

$$S_i=q_i+\lambda a_i-\lambda(m_i-a_i)=q_i+\lambda(2a_i-m_i).$$

For specialist s and competitor u,

$$S_s-S_u=(q_s-q_u)-\lambda[(m_s-m_u)+2(a_u-a_s)].$$

Thus s can strictly win only if its quality advantage exceeds the bracketed affinity disadvantage multiplied by lambda. This is the exact test for non-saturated states.

For a specialist saturated on a different niche and an unused uniform learner, the scores reduce to q_s−lambda and q_u+lambda/R. The specialist needs

$$q_s-q_u>\lambda(1+1/R).$$

Here q=L/(L+MSE), with L=1.01 and finite nonnegative MSE, so 0<q≤1 and q_s−q_u<1. Therefore lambda≥R/(R+1) makes a strict specialist win impossible in these states. At R=4 and lambda=1.5, the required advantage is 1.875, larger than the entire quality range. The formal closed [0,1] case has an endpoint tie at the threshold; finite-MSE quality cannot attain that endpoint pair.

For an approximately saturated specialist alpha_(s,A)≥1−epsilon and an approximately uniform unused learner whose entries differ from 1/R by at most zeta, the affinity disadvantage is at least 1+1/R−3(epsilon+zeta). This yields a sufficient exclusion condition; the exact pairwise expression is tighter. [MATHEMATICS.md](MATHEMATICS.md) gives the derivation, symmetric residual case, assumptions and boundary distinctions.

The gate instead solves

$$\max_i S_i\quad\text{subject to}\quad q_i\ge\max_jq_j-.05.$$

A maximum-quality learner is always eligible. Therefore the selected learner is within .05 **measured quality points** of the best learner. This is not a 5% MSE guarantee, a population-generalization bound, or a retention theorem. A good current predictor can still receive an update that damages another task. The sign of that damage depends on cross-task gradients, not current quality alone. All 19,200 post-prefix gated decisions satisfied the bound; the largest measured shortfall was .0493864.

## Offline decomposition of the previous saved first-B states

No full training runs were used for this analysis. We reconstructed 12 saved acquisition states from the previous study, including four where A and B share a family. In those four related states:

| Counterfactual score | Chose the A-trained specialist |
|---|---:|
| Competence only | 4/4 |
| Bonus only | 0/4 |
| Penalty only | 0/4 |
| Original bonus plus penalty | 0/4 |
| Quality-gated original score | 3/4 |

**Both terms independently caused exclusion in these observed states.** The penalty alone is structurally overwhelming at lambda=1.5. The bonus alone is not universally overwhelming at this lambda, but it exceeded these four realized quality advantages. It would be inaccurate to attribute all observed failures solely to the penalty.

The fourth gated state has only a .00519 quality advantage, inside the fixed .05 margin, so the gate legitimately leaves both learners eligible. These are fixed-state counterfactual choices, not four new learning experiments. The full [decomposition CSV](results/mathematics/saved_first_B_decomposition.csv) retains the score components and exact inequalities; [verification](results/mathematics/verification.json) also checks 5,000 non-saturated identities and 100 transformed-loss bounds.

## Prediction results and uncertainty

The primary endpoint is served pre-update MSE over the 800 rounds after shared A training. Each environment is averaged over its two initializations before inference. Lower is better.

| Return condition | Original GAUSE | Gated GAUSE | Competence-only | Matching |
|---|---:|---:|---:|---:|
| A unchanged | .32098 | .23889 | .30212 | .24957 |
| A changed | .39147 | .33246 | .40064 | .32295 |

The predefined effect is the average of six **within-environment relative differences**, not the relative difference between the above grand means. Negative values favor gated GAUSE.

| Comparator | A unchanged: relative harm, 95% paired t interval | A changed: relative harm, 95% paired t interval |
|---|---:|---:|
| Original GAUSE | −16.7% [−41.1%, +7.7%] | −12.6% [−28.1%, +3.0%] |
| Competence-only | −19.8% [−37.0%, −2.6%] | −15.7% [−34.7%, +3.3%] |
| Matching | −3.9% [−12.8%, +5.0%] | +2.8% [−9.2%, +14.9%] |

The gate's means are encouraging against original GAUSE, especially for AB|CD, but both primary t intervals include zero. Against competence-only, the unchanged condition passes the prediction-benefit rule; the changed condition remains inconclusive. Against matching, neither condition establishes the required 10% benefit. Retention protection fails against all three comparators, so **none passes the joint screen**.

Prediction-only noninferiority at the separate +5% margin passes against original and competence in both conditions, and against matching only when A is unchanged. Adding the required retention protection makes all these joint noninferiority conclusions fail. No comparison with gated GAUSE establishes prediction equivalence in both conditions. Nonsignificance is not equivalence.

The 64-resample stratified sensitivity intervals are narrower in several comparisons: for example, gated versus original is [−25.7%, −7.7%] unchanged and [−18.9%, −6.2%] changed. They do not replace the locked t-interval decision. With only two environments per grouping and six total, uncertainty is substantial. These are exploratory intervals without multiplicity correction; repeated rounds and paired return conditions are not additional independent environments.

![Cumulative prediction error](figures/prediction.png)

![Paired environment effects](figures/paired_effects.png)

## Acquisition improves, but A can be damaged

All four fresh related first-B states selected the A-trained learner under gated GAUSE, competence-only and matching; original GAUSE selected the unused learner in all four. This is a new sample, distinct from the earlier offline 3/4 gate result.

On those four related histories, B's 100-round mean prediction error falls from .32271 under original GAUSE to .16278 under each alternative. However, A's frozen-probe error rises from .17847 before B to .34654 afterward. Original GAUSE preserves .17847 because it trains the other learner. Sharing a task family makes transfer plausible; it does not make every finite training update harmless.

Across all 12 histories, A's pre-B probe error is .27274 in every arm. Its post-B served error is .27274 for original GAUSE, .49421 for gated GAUSE, .72212 for competence-only and .51576 for matching. Gated GAUSE breaches the predefined original-A protection tolerance versus original GAUSE in **five of six environments**. Its served and best-available values are identical here, so this loss cannot be explained away by choosing the wrong prediction server.

After first A/B/C/D acquisition, the intended grouping is recovered in:

| Arm | Correct histories out of 12 |
|---|---:|
| Original GAUSE | 8 |
| Gated GAUSE | 12 |
| Competence-only | 7 |
| Matching | 10 |

These are descriptive counts, not 12 independent environments. Original GAUSE again fails all four AB|CD histories. The gate fixes this structural grouping failure but does not dominate matching in cumulative prediction or retention. After drift, the original family partition is only a coarse compatibility diagnostic.

![Task grouping](figures/discovery.png)

## Returns, protection and serving

On unchanged-return rounds, MSE is .19987 original, .11650 gated, .15444 competence-only and .13172 matching. In the changed condition, separate the unchanged B/C/D returns from changed A:

| Phase in changed condition | Original | Gated | Competence-only | Matching |
|---|---:|---:|---:|---:|
| Unchanged B/C/D returns | .26754 | .17737 | .22396 | .17175 |
| Changed A returns | .38033 | .39947 | .44423 | .36518 |

The gate's lower total error versus original GAUSE should therefore not be described as uniformly better adaptation. On changed A itself, its average error is higher.

After the first changed A block, dormant B/C/D served MSE is .94911 original, .86907 gated, 1.16217 competence-only and .72821 matching. Best-available MSE is respectively .87327, .82911, .95171 and .68276. Gated GAUSE is better on average than original and competence here, yet still violates environment-level retention guards. Relative to matching, dormant served retention fails in five environments, and best-available retention in four. In environment 14003, gated versus matching is 1.19675 versus .81001 served, and 1.07361 versus .69225 best-available. There is substantial capability loss even with an offline ideal server.

The six protected endpoints, every harmed environment and all paired statistics are published in [decisions.json](results/reporting/decisions.json), [aggregate.csv](results/reporting/aggregate.csv) and [paired_comparisons.csv](results/reporting/paired_comparisons.csv). A good average does not erase these violations.

![Retention and serving-gap decomposition](figures/retention_decomposition.png)

![First-return recovery](figures/recovery.png)

## Does affinity still matter inside the gate?

The following are same-state diagnostics **on the gated trajectory**, rather than comparisons with another arm's different learned state.

| Phase | Gate changes original winner | Affinity changes competence-only winner | Singleton eligibility |
|---|---:|---:|---:|
| New B/C/D acquisition | 12.17% | 1.92% | 94.28% |
| Unchanged returns, unchanged condition | 0% | .033% | 99.90% |
| Unchanged B/C/D returns, changed condition | .028% | .056% | 99.39% |
| Changed A returns | 3.67% | 2.13% | 94.50% |

All recorded affinity changes are strict quality differences within the allowed margin, not exact quality-tie artifacts. Most choices coincide with greedy competence at the same state, but rare choices alter later training paths. Only **one of 24 complete paired gated/competence trajectories** has identical training recipients, served losses and final parameters. Affinity states differ even in that case because competence-only stops updating them after the common prefix.

It would therefore be wrong to report that the gate simply reproduces competence-only. There is evidence that the retained competition affects learning, including the unchanged-condition prediction gain and grouping counts. There is not sufficient evidence for a useful general advantage over both simpler alternatives under the joint criteria.

## Drift can remove useful protection

During changed-A rounds, the gate excludes the established A incumbent in 20.79% of decisions. This is not all caused by overriding GAUSE: in many such states the original score already prefers the other learner. The gate specifically overturns an original-score choice of the incumbent in 3.67% of changed-A rounds: **88 overrides across the 12 changed trajectories**.

For these overrides, an observer computes one alternative SGD update on a temporary copy using the original winner, then discards it. The actual learning trajectory is untouched. In **16 of 88** changed-A overrides, this alternative gives better mean seen-dormant probe performance and no worse current-task best-available probe performance. Thus some exclusions are locally avoidable under the stated diagnostic. This is not proof that retaining the incumbent for a complete return block would improve future performance.

For example, environment 14003, initialization 4402, round 474: the gate excludes incumbent 0 and trains learner 1. Its one-step mean dormant-loss increase is .15684, versus .07028 for the alternative incumbent update; its current-task best-loss increase is .02035, versus zero for the alternative. Near-best current competence did not identify the better learning recipient on these probes.

During acquisition, 117 of 438 overrides meet the same local-domination test. The acquisition observations are identical across the two return conditions and must not be counted as two independent replications. There are no overrides on unchanged-condition returns, and one on unchanged B/C/D returns after drift, which also meets the local test. The 965 executed shadow assessments include the duplicated acquisition condition records. None is training available to the allocator.

![Local alternative-update trade-offs](figures/shadow_tradeoff.png)

## Sampling instability, interference and switches

Two independent 16-example diagnostic minibatches at the exact same pre-update model state give different eligibility sets in 10.69% of acquisition rounds and 10.13% of changed-A rounds. Their gated winners differ in 4.19% and 5.29%, respectively. On unchanged-condition returns the corresponding rates are .18% and .067%. These isolate minibatch sampling variability from model changes, while combining input sampling and observation noise. They do not establish that sampling variability caused every harmful update.

Temporal eligibility turnover is 10.80% during acquisition and 10.40% on changed-A returns; these temporal rates include both learning and sampling effects. All observer quantities remain unavailable to allocation.

Actual per-task recipient switches average 12.0 during gated acquisition versus 17.83 original, 41.75 competence-only and .17 matching. On changed-A rounds the averages are 10.75, 2.58, 11.58 and zero. Matching changes 2.17 ownership-map entries during acquisition on average and none on returns. A map-entry change is distinct from a switch in the task's actual training recipient.

On changed-A rounds, mean positive dormant loss increases per seen-dormant-task update are .02122 original, .02636 gated, .02592 competence-only and .02076 matching. Mean loss decreases, measuring local positive transfer, are .01552, .02122, .02131 and .01574. The gate produces both more local damage and more local transfer than original GAUSE here. These sums/means are diagnostic descriptions, not independent causal estimates of total long-run retention; serving is held fixed within each one-step comparison.

![Gate and sampling diagnostics](figures/gate_diagnostics.png)

![Local interference and positive transfer](figures/interference.png)

## Verification and resources

- 136 tests pass: 115 preserved tests and 21 new tests covering the constraint, ties, unchanged baselines, causal serving, shared prefixes, permutation invariance, resume, and observer noninterference.
- Every one of the 24 branch groups has four byte-identical starting checkpoints. All 48 paired arm histories are identical across conditions before drift, through 400 updates.
- Read-only verification reconstructs all 86,400 conceptual learning decisions, serving choices, affinity updates and local diagnostics; all 172,800 noise-counterfactual decisions; and all 5,184 evaluation events from saved checkpoint weights. It runs no new training trajectory.
- Each trajectory has 448 parameters, 14,400 gradient examples and one actual update per round. Shared prefix reuse yields 79,200 unique reporting learning updates rather than 86,400 physically repeated updates. Reporting adds 965 discarded shadow assessment updates.
- Eight profile trajectories cost 9.01 worker CPU-seconds; 96 reporting trajectories cost 108.27. Combined experiment CPU is **117.28 seconds**, with two workers and one numerical thread each. Reporting wall time is 62.84 seconds. Peak recorded worker RSS is about 80.6 MiB. No GPU, cloud service, robot or external dataset was used.
- Observer CPU and RSS are included. Resource tables separately record extra diagnostic batches, frozen probes and shadow gradients. Parameters and actual learning opportunities are matched; total assessment work is not identical because shadows occur only on gated overrides. CPU timing is the runner's measured worker total, not a claim about all editing, tests, plotting or read-only verification overhead.
- No unresolved CPU reservation remains. The 7,200 CPU-second experiment ceiling was respected. All **2,599 previously tracked files** match the previous commit byte for byte.

[VERIFICATION.md](VERIFICATION.md) and [verification_final.json](results/verification_final.json) give the reproducibility checks and limits. All raw runs, source snapshots, summaries, tables and eight PNG/PDF figure pairs are included in this directory.

## Recommendation and stopping decision

Keep this as a mechanism result: the original affinity score can structurally exclude a competent specialist; a quality gate can repair that exclusion and improve grouping; immediate competence protection does not ensure safe learning or retention. The gated candidate is not ready to become the default algorithm or a claimed improvement over matching.

The results justify **reconsidering specialization history as the central allocation objective**. A stronger future question is: which learner's next update is expected to improve population capability while causing the least damage to existing tasks? An interference-aware objective would need estimates of marginal learning benefit and cross-task damage, with explicit uncertainty and resource costs. Those estimates cannot be replaced by current prediction quality alone, and the evaluator-only labels/probes used here cannot silently become free training information.

Rare affinity-based choices do have measurable effects, so this study does not prove all affinity mechanisms useless. The practical evidence supports studying a better learning-allocation objective rather than adding another untested gate or tuning delta until this sample passes. That is a recommendation for a separately approved study, not an implementation started here.

The authorized investigation is complete. No broader M2/M4 sweep, further algorithm modification, world-model/control application, or GAUSE v5 release has been initiated.
