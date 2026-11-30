# GAUSE investigation and final research reassessment

**Recommendation: conclude the existing GAUSE algorithm-development investigation, preserve it as a mechanism study and historical baseline, and treat any future long-horizon allocation work as a separately formulated research project.** The evidence does not justify another automatic GAUSE modification or a v5 release.

The final authorized diagnostic is complete. A more informed, privileged version of the existing one-step U=G−D allocator still loses to ordinary matching in all six environments. Its paired primary prediction-error disadvantages are **8.43%** without drift and **11.77%** with drift, and it fails the retention guard in both conditions. Better estimation helps modestly, but does not rescue the objective on this benchmark.

This report consolidates the original audits, null and capacity controls, linear and neural pilots, assignment follow-up, quality gate, practical interference allocation and final privileged rollout. It separates mathematical results, controlled comparisons, descriptive evidence and unresolved explanations. The detailed [final diagnostic](../privileged_rollout/REPORT.md), [mathematical reassessment](MATHEMATICS.md), and [literature and research options](LITERATURE_AND_OPTIONS.md) provide the supporting analysis. Review completed 30 November 2026.

## The original hypothesis and the distinctions that mattered

GAUSE proposed that competitive updates and niche affinities could organize a bounded population into specialists, preserving dormant knowledge while permitting adaptation. The historical README's stronger thesis linked retention to assignment independence from current task reward and presented competitive exclusion as a parsimonious way to obtain stable specialization. It also treated a high Specialization Index at λ=0 as evidence that competition alone generated specialization.

The investigation separated five questions that this narrative had combined. Does a weight vector become concentrated? Do different learners acquire useful capabilities? Does the population retain those capabilities? Can the server retrieve them before seeing the target? And does the complete system outperform simpler allocation under comparable resources? A positive answer to one does not answer the others.

“GAUSE” also did not identify one fixed algorithm. The historical source at `68882617cebdcf480d1320eb6bc227961e9f2b9c` contained at least eight update loops with materially different scores, reward semantics and affinity updates. The later studies therefore use explicitly named and frozen variants. A practical gain-minus-damage rule developed during the investigation is not evidence that the original affinity rule was correct.

The corrected online contract makes serving and training separate decisions. The system serves a prediction using past information; after observing feedback, it decides which learner receives the permitted update. Its state includes parameters, serving estimates and memory, not merely affinity weights. Capability is evaluated independently of the serving rule so that forgetting can be distinguished from retrieving the wrong learner.

## Evidence conventions

| Evidence type | What it can establish | Examples here |
|---|---|---|
| Mathematical result | An identity, guarantee or counterexample under explicit assumptions. | EG log-odds; bounded-quality exclusion; population-minimum blindness; investment counterexample. |
| Controlled experimental finding | The effect of a specified intervention under the tested streams, budgets and protocol. | Shared-prefix quality gate; damage versus gain-only; practical versus privileged assessment. |
| Descriptive observation | An observed relationship without isolating its cause. | Frequent switching co-occurs with worse prediction; grouping success differs across methods. |
| Speculative explanation | A plausible mechanism that the current evidence cannot uniquely identify. | Learning continuity mediates the matching advantage; particular weaker neural learners would repay investment. |

A failed success criterion is not a proof of equivalence or universal failure. Conversely, a favorable mean or isolated confidence interval does not override the predefined joint prediction/retention criterion. The independent environment—not an update, example or duplicated return condition—is the main uncertainty unit in the later experiments.

## Sequence of completed investigations

| Stage | Main question | Reporting scope | Main finding |
|---|---|---|---|
| Historical audit and reconciliation | What algorithm and evidence exist? | Version/source audit, 11 initial checks, imported tabular archive and targeted reproductions | No single canonical reference; several headline interpretations do not survive matched controls or corrected semantics. |
| SI null and capacity controls | Do concentration and retention isolate competition? | Random-winner null; capacity-matched historical retention comparison | SI arises without task information; the six-slot monolith removes the claimed population memory advantage in that test. |
| Linear pilot | Does competitive allocation change learning beyond simple ownership? | 48 primary + 12 indexed-monolith runs | V4 and fixed assignment have the same parameter trajectories up to permutation; a small prediction difference is serving ties. |
| Neural go or no go | Does allocation matter with shared neural parameters? | 144 reporting runs, separate development/profiling | Homogeneous hints are uncertain; heterogeneous V4 loses; joint success screen fails. |
| Assignment discovery versus continuation | Is discovery useful, or continued competitive adaptation? | 120 reporting + 10 profile runs | Matching finds all groupings; V4 misses AB/CD cases; continued V4 adaptation has no reliable general benefit. |
| Quality gate | Is affinity blocking a currently better recipient? | 96 reporting + 8 profile runs | Gate repairs the targeted exclusion, but gives no robust matching advantage and fails retention guards. |
| Practical interference allocation | Does prospective damage improve learning allocation? | 96 reporting runs | G−D substantially beats gain-only, yet loses to matching in every environment. |
| Final privileged rollout | Is poor assessment the main remaining obstacle? | 24 new trajectories; 96 controls reused | Better information gives modest gains; matching still wins every environment and retention guard still fails. |

These counts are stage-specific, not independent replications of the same experiment. Algorithms, benchmarks and selection histories differ across stages. Development runs, source checks and tiny unit-test trajectories are separately recorded; reporting counts must not be added to imply one large confirmatory sample.

## Historical audit and reconciliation

The [independent review](../initial_review/audit/01_independent_review.md), [implementation and mathematical audit](../initial_review/audit/02_math_and_implementation_audit.md), and [reconciliation](../reconciliation/REPORT.md) identified several foundational issues.

The paper's centered affinity bonus, the core's piecewise niche score, the continual-learning score and the headline pipeline did not implement the same policy. Some code reinforced the winner as a success even when its actual reward was zero. An audit example produced a posterior mean .98077 after 100 such wins. Historical seed-zero handling, priors and numerical behavior also differed from the stated specification.

Some headline domain “performance” was constructed from SI and noise, rather than independently measured predictive performance from a trained model. Historical neural comparisons mixed population capacity with allocation, and some evaluation selected or scored after current targets or updates were available. These are specific findings about the audited implementations, not a statement that every historical result was fabricated or every dataset unused. The preserved original files retain their exact historical claims; this report is the current evidential interpretation.

The audit also rejected the universal implication that reward-dependent assignment must forget and reward-independent assignment must retain. A reward-sensitive router can avoid sending harmful foreign updates to a dormant specialist. A fixed assignment can put incompatible tasks on the same insufficient-capacity learner. Retention depends on damaging updates to the storing representation, the memory model and retrieval, not assignment's reward dependence alone.

### Specialization Index under a null

Normalized exponential reinforcement concentrates weights as random win counts diverge. With unit updates and uniform initial weights, an affinity row is proportional to exp(ηWᵢᵣ), where Wᵢᵣ counts wins on each regime. Nothing in that identity requires predictive information.

The supplied random-winner null had mean SI .663; the independent joint-population calculation gave .66097. The historical README's λ=0 value was .650. Thus that SI headline does not distinguish useful specialization from concentration generated without scores or data. SI can describe organization, but must be accompanied by capability and prediction evidence.

### Retention after matching total memory

On the audited historical recurrence stream, post-reactivation error was approximately 1.015±.008 for a one-slot monolith, .283±.007 for the six-learner population with one slot each, and .253±.001 for a six-slot monolith. These are the historical reported dispersions over algorithm seeds, not newly computed environment-level confidence intervals.

The large population-versus-one-slot difference was therefore explainable by total memory. This does not establish that all neural population benefits are memory effects; it invalidates the allocation-specific interpretation of that particular unmatched comparison. The strongest retention headline also relied on λ=1.5; smaller values behaved very differently on that stream.

### What the large tabular pilot did and did not show

The imported pilot contained 14,560 runs: 14 development environments, 52 arms and 20 seeds. Against the best observed plain baseline, reconciliation classified the fixed reference as favorable in one environment, unfavorable in nine and unresolved in four. Baseline selection was post hoc, some controls were added later, and the main “regret” metric was a post-update nominal mean-loss gap rather than causal pre-update prediction regret. Those distinctions limit confirmatory claims.

The heterogeneous E6 environment supplied a genuine allocation opportunity: first-fit scored .14827, the fixed GAUSE reference .13356, the selected single-factor variant .09696 and a static privileged assignment .03239. The strong favorable figure belonged to the selected variant; the fixed reference's paired interval crossed zero. Exogenous skill multipliers and an average-skill monolith also made that population comparison easier than a capacity-only interpretation suggests.

Staleness gains transferred to simpler controls: for example abrupt-drift GAUSE .06505 versus first-fit .05956, gradual drift .06000 versus .05791, and recurrence .05461 versus monolith .05659. These supported investigating adaptation separately; they did not identify a competition-specific advantage. Twenty-four targeted reruns reproduced saved precision, but the full 14,560 archive was not rerun.

## Capacity-matched linear pilot

The [linear pilot](../linear_pilot/RESULTS.md) replaced slot bookkeeping with actual learned vectors and causal serving. It used two eight-dimensional linear learners, 16 trainable parameters in total, one update per round, paired streams and a common EMA server.

V4 and simple fixed assignment had identical parameter states up to a fixed learner permutation at all 1,001 recorded states. Their average MSE difference of .00171922 came from two serving ties, not improved training allocation. An indexed monolith implementing the same separate parameter bank matched fixed assignment exactly.

Protection was real in this setup: after changed A, dormant-B error was about .01025 under fixed/V4 ownership, versus 1.27060 for competence allocation and 1.74406 for round-robin. The simpler ownership mechanism explained it. This experiment did not settle what happens when tasks share nonlinear features: one learner per task made ownership easy, and the indexed monolith was a parameter bank rather than a fully shared network.

## Neural go or no go

The [neural pilot](../neural_pilot/REPORT.md) tested 448 total trainable parameters in homogeneous and heterogeneous populations and an equal-parameter shared monolith. Parameter counts were matched, but function classes and exact arithmetic costs were not identical. Related tasks and shared features created actual transfer and interference.

Across three reporting environments, homogeneous V4's mean prediction error was about 20.5% lower than selected fixed assignment without drift and 10.5% lower with drift. Much of the gain came from one environment; environment-level intervals crossed zero. Heterogeneous V4 was about 12% worse than selected fixed assignment. The shared monolith had the best heterogeneous online averages but poorer dormant retention. Neither architecture passed the joint prediction/retention screen.

The pilot therefore established a nontrivial neural allocation question, not a successful GAUSE result. The heterogeneous deficit included both poorer best capability and serving mistakes. Its three task groupings were unbalanced and omitted AB/CD entirely, motivating the later balanced grouping test. Matching was weaker in this initial protocol than in later controlled studies; the final ranking must not be projected backward as if the same algorithm starts and environments had been used throughout.

## Assignment discovery versus continued adaptation

The [assignment follow-up](../assignment_followup/REPORT.md) used six new environments balanced over all three groupings, and paired post-discovery forks. It compared continuous policies with policies frozen at the same acquired state.

Matching discovered the correct grouping in 12/12 acquisition runs. V4 did so in 8/12, failing every tested AB/CD case with unbalanced ownership. Matching then made no post-acquisition assignment changes, so its continuous and frozen trajectories were identical. Continued V4 versus frozen V4 had mean relative post-branch prediction harms of +15.4% without drift and +8.6% with drift, with intervals crossing zero. There was no reliable general continuation benefit, nor a universal guarantee that freezing helps.

This exposed a specific scoring problem. When a learner's affinity is saturated on A, the score for a related new B can heavily penalize that already useful learner while favoring an unused one. Actual saved first-B states showed the better current predictor losing the allocation decision. This provided a concrete mechanism to test rather than a reason for an unconstrained redesign.

## Quality-gated competition

The [quality-gate study](../quality_gate/REPORT.md) first derived the bounded-score issue. For the relevant saturated-specialist versus unused-uniform comparison, the better learner needs a quality advantage exceeding λ(1+1/R). At R=4 and λ=1.5 that is 1.875, impossible for quality values bounded between zero and one. Both the affinity bonus and commitment penalty contributed in the saved-state ablations; blaming only the penalty would be incomplete.

A fixed gate admitted only recipients whose measured quality was within .05 of the best. This guarantees a bound on measured quality shortfall, not future prediction error or retention. It repaired the targeted first-B exclusion: the related-task learner was reused in all four relevant new cases, and acquisition grouping improved from 8/12 to 12/12. Immediate B error improved while A suffered more interference.

The gate's primary relative differences versus matching were −3.9% without drift and +2.8% with drift, both intervals crossing zero. It failed the retention guard against all three comparators. The correction fixed an identifiable score pathology but did not create a reliable overall advantage. That result motivated measuring the consequences of candidate updates directly.

## Practical interference-aware allocation

The [interference study](../interference_allocation/REPORT.md) tested one-step prospective updates using an unchanged common A prefix, equal actual update budgets, matched assessment-memory allowances, and two matching baselines. It compared gain-only preview with U=G−D, where damage is measured through task-level population capability.

The damage term was useful. Practical G−D improved primary error over gain-only by 38.35% without drift and 22.90% with drift and passed its retention comparisons. On independent probes, damage estimates correlated strongly with actual local damage, and most overrides of gain-only reduced it. It would be wrong to conclude that the estimator never detects interference.

However, G−D lost to ordinary matching in all six environments, by 11.93% and 16.87% in paired mean primary error, and failed the retention guard. It was unresolved against memory matching. Its acquisition grouped tasks correctly in 8/12 runs versus 12/12 for both matching baselines. Frequent within-task recipient switches and zero population gain for individually improving learners suggested limitations beyond a purely inaccurate damage signal.

Same-state independent-probe diagnostics were still local comparisons: they did not show what a better-informed allocator would do over its own changed trajectory. The final experiment resolved that specific missing comparison.

## Final privileged rollout

The [final diagnostic](../privileged_rollout/REPORT.md) adds only 24 new trajectories and verifies compatibility of all 96 reused controls. It keeps the existing U, population minimum, damage coefficient, omitted positive-transfer treatment, mandatory-update rule, per-round selection, architecture, learning rate, causal server and committed-update budget.

At every post-prefix decision it supplies 256 fresh noisy assessment examples per already observed task, including dormant tasks. Samples are separate from training and final evaluation and are discarded after use. The allocator receives no future observations, future changes or unseen-task labels. Access to dormant generating distributions is explicitly privileged and unavailable to the practical allocator.

| Allocator | Primary MSE without drift | Primary MSE with drift | Dormant served loss after changed A |
|---|---:|---:|---:|
| Matching | .21685 | .35497 | .62640 |
| Memory matching | .24052 | .38725 | .67784 |
| Gain-only preview | .39643 | .54173 | 1.19738 |
| Practical G−D | .24242 | .41560 | .73995 |
| Privileged G−D | .23443 | .39723 | .70598 |

Against matching, privileged relative primary harm is +8.43% with 95% CI [1.58%,15.28%] without drift and +11.77% [2.10%,21.43%] with drift. All six paired environments favor matching. The six-endpoint retention guard fails in both conditions. Against gain-only, privileged passes the benefit and protection criteria; against memory matching, differences are unresolved.

Relative to practical G−D, privileged improves by 3.11% and 4.42%. That is below the predefined 10% practical threshold; the changed-condition retention guard also fails in one environment. Identical-state diagnostics confirm lower assessment errors and somewhat better utility choices. Larger/fresh samples and dormant access are one bundled information intervention; their individual contributions are not isolated.

The new policy also switches less than its practical version. Acquisition within-block flips fall from 45.92 to 29.58, while matching averages .50; changed-A flips fall from 36.92 to 24.83, versus zero for matching. Matching's balanced ownership, continuity, map-change cost and EMA smoothing remain plausible advantages. **No experiment isolates switching as the cause of the performance gap.**

The privilege costs 742,400 extra labeled examples per trajectory. Native forward examples rise from 350,400 practical to 3,012,800 privileged, and native computation plus sample generation averages .66395 CPU seconds versus .32989 practical and .15279 matching. This is an informative diagnostic, not a fair deployable competitor or efficiency claim. Its finite samples do not create an exact expected-utility oracle or universal performance ceiling.

## What now explains the apparent advantages

| Earlier apparent advantage | Simpler or more limited explanation supported by the investigation |
|---|---|
| High SI proves useful competitive specialization | Exponential reinforcement concentrates random wins; capability and prediction must be measured separately. |
| Population retention proves competitive allocation is necessary | Total storage explains the audited slot result; fixed ownership explains the linear learned-parameter result. |
| Drift gains identify a special competition mechanism | The same staleness response also benefits simpler allocators. |
| Better quality should always determine the training recipient | Quality can miss future development and cross-task damage; serving competence and training value are distinct. |
| A repaired affinity score should yield a stronger system | The gate fixes a local exclusion, but its retention trade-off prevents overall success. |
| Interference measurement is useless because matching wins | Damage substantially improves gain-only; it is useful but insufficient in the tested objective. |
| Better utility estimation should close the matching gap | The privileged trajectory intervention improves estimation and modestly improves prediction, but matching still wins. |
| Frequent switching explains the whole gap | It is associated with the gap in some phases; estimates, grouping and learned states remain confounded. |

The strongest positive findings concern **capability protection and the value of accounting for damage relative to gain-only**. The strongest negative findings concern the universal reward-independence thesis, SI as standalone evidence, unmatched capacity claims, the saturated affinity score, and the tested one-step utility as a replacement for matching. The value of targeted long-horizon investment and the causal role of switching remain unresolved for these neural runs.

## Mathematical implications

The [derivations](MATHEMATICS.md) identify limitations that exact assessment would not remove. A learner improving from loss 2 to 1.2 receives zero population gain if another learner remains at loss 1. A quadratic counterexample shows that investing twice in such a learner can later beat repeatedly improving the incumbent, even with exact losses and equal update costs. This establishes a possible failure of greediness; it does not prove that these particular neural learners would repay that investment.

If positive transfer to inactive tasks is P, immediate total observed-task capability improvement is G−D+P, not U=G−D. The sum of damage also weights task labels equally, so its effective trade-off depends on how many tasks are counted. Mandatory negative-utility updates can cause local harm, although negative U does not imply harm when omitted transfer offsets it. Saved data quantify all three phenomena without training new policies.

A long-horizon formulation would value changes to the whole learning state through expected future served loss. That is a stochastic-control or metareasoning problem with costs and partial information. Writing its Bellman equation clarifies the objective but does not solve it or establish novelty. The literature already studies improving arms, coupled reward evolution, computation selection and predictive continual learning.

Matching's structural prior is well suited to two equally sized task families. It can fail in a separately motivated setting with unequal group sizes, unequal costs or changing relationships. Such settings should be justified independently, then compared against appropriate unbalanced or cost-aware assignment—not selected simply to make GAUSE win.

## Limits of the complete investigation

The later neural evidence is small and synthetic: labeled low-dimensional regression tasks, two learners, four tasks, short repeated blocks, a known resource contract and one specific drift pattern. Groupings are balanced by design; environments were selected using generator metadata. There are six independent environments in the final stage, two initializations each, and no broad sensitivity study of architectures, noise, task frequency or horizon. Initializations and return conditions share observations and prefixes, so they do not multiply the number of independent environments.

The stages are adaptive research. Later tests were motivated by earlier failures; the final diagnostic reuses an already inspected benchmark. Source/protocol locking prevents silent within-stage changes, but does not transform the sequence into a single untouched confirmatory test. The t intervals assume an interpretable environment sample and are unadjusted across many endpoints. Stratified resampling has only two environments per grouping. Failure of a margin or guard should be interpreted within that design.

Equal parameters, memory allowance and committed updates do not equalize function class, scoring arithmetic, information or runtime. The final privilege deliberately violates ordinary observation access. Strong replay and modular continual-learning methods were reviewed but not all implemented as cost-matched neural controls. The study therefore ranks the tested mechanisms, not the entire field.

Capability diagnostics use finite probes; minima and local counterfactuals are not exact population expectations. Same-state alternatives do not reveal alternative long-run trajectories. Although the final privilege makes a complete trajectory intervention, it bundles sample size, freshness and dormant-task access. It does not test exact expected U, positive-transfer credit, optional updates, exploration or planning.

The historical implementation audit and targeted reproductions do not independently rerun every published real-data pipeline. The original files are preserved for provenance, including claims the later evidence no longer supports. There is no physical world model, closed-loop control, real-robot test or validated PhD application in this sequence.

## Publication potential and future decision

The completed work warrants a transparent technical report and reusable evidence archive. Its possible scientific contribution is a mechanism investigation showing why concentration, capacity, assignment, retrieval and future learning value must be separated. It is not yet a demonstrated new algorithm or general allocation theory.

The [publication assessment](LITERATURE_AND_OPTIONS.md) compares this contribution with task grouping, interference-aware routing, rising and graph-triggered bandits, curricula, metareasoning and continual-learning objectives. It identifies the missing evidence for three possible paper framings. A concise mechanism paper might eventually be defensible if it establishes significance beyond this repository; a full algorithm-paper recommendation would be premature. The analytic investment example is a useful counterexample, not a claimed novel theorem.

| Option | Decision |
|---|---|
| A. Conclude current GAUSE development and preserve findings | **Do now.** The authorized diagnostic and reassessment are complete. |
| B. Reframe long-horizon allocation with stochastic optimization/control | Consider only as a separate problem with a precise theoretical gap and explicit feedback/cost model. Not an automatic next GAUSE variant. |
| C. Study applications where balanced matching is inadequate | Consider only when an external requirement motivates the imbalance or coupling, with stronger matching comparators. |
| D. Preserve GAUSE as a historical baseline and pursue another direction | **Preferred broader strategy** if B cannot identify a nonredundant question. Compatible with A. |

The open idea worth retaining is when investing in a currently weaker learner creates future population benefit. It has substantial prior art, and the present work does not establish a new solution. A future project must justify what is unknown, observable and achievable under its resource contract before adding algorithms.

## Completion and stopping record

The final experiment ran locally on two CPU workers with one numerical thread each. It used 45.819 new summed worker CPU seconds; the conservative experiment ledger including the previous interference-stage charge is 555.791 seconds of the two-CPU-hour ceiling. No GPU, cloud server or robot dataset was required. Offline analysis, tests and report preparation are distinguished from experimental training charges.

All 171 tests passed. Source locks, baseline compatibility, all new raw hashes, common-prefix equality, causal timing, independent data, candidate reuse and resume behavior were checked. Offline reconstruction verified all 24 new trajectories, 1,296 evaluation matrices and 960 saved-weight assessment states; the separate statistical audit reconstructed all 256 comparison rows. Every one of the **4,316 previously tracked files** is byte-preserved. New material is confined to `research/privileged_rollout/` and `research/final_reassessment/`.

The imported tabular work explored multiple mechanism variants, and later studies provide focused evidence about scoring and allocation. The originally proposed broad M1–M6 program is **not complete**: no new M1 policy-learning study, M4 sweep, full factorial M6 selection, or comprehensive M5 trigger-response study was conducted. Changed-return tests measure adaptation outcomes but do not isolate drift detection. This closure must not be relabeled as completion of all planned mechanism experiments.

No further algorithm changes, switching or exploration experiments, multi-step planning, world-model/control application or GAUSE v5 release follows this report. Completed work is published under the standing instruction to push to GitHub main. The investigation stops at this decision point.
