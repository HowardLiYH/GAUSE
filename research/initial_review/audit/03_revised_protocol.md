**D3 — Revised experimental protocol for methodological review**

This is a proposed protocol, not a record of completed M1–M6 experiments. The foundational corrections in D1–D2 must be resolved before the framework is implemented. Numerical thresholds below are explicit proposed decision rules; they are not inferred findings or universal scientific standards.

**1. The experiment contract comes before the factors**

Maintain three separate objects:

- **Historical references:** exact frozen implementations and their original evaluation semantics, named by file and commit. Reproduction outputs go in new directories. Never rewrite historical result files.
- **Standardized evaluation adapters:** record all differences from historical execution, especially prediction-before-update, common feedback, serving policy, budgets and RNG. Label results “v4-derived under standardized evaluation” when behavior changes.
- **Candidate architecture:** explicitly named mechanism choices built on the standardized contract. Do not call it v5 before selection.

For the retention study, the CL reference has per-regime TS in the tabular case, commitment-score selection, WTA learning, quality-weighted EG, and no drift trigger. The paper/core variants remain separate controls. A versioned algorithm card must specify initial priors/affinities, tie breaking, reward transform, quality measurement time, rate schedule, feedback mask, update recipients, capacity model, serving rule and all clocks.

At each stream step, use this timing:

```mermaid
flowchart LR
  A[Input and permitted context] --> B[Choose server and predict]
  B --> C[Record prediction and reveal target]
  C --> D[Measure permitted feedback]
  D --> E[Score training utility and allocate budget]
  E --> F[Train selected learners]
  F --> G[Update affinities and detector state]
  G --> A
```

The recorded prediction cannot be changed after target revelation. A separate post-training evaluation measures recovery. Zero-shot reactivation evaluates a frozen state before the first feedback/update from that returning regime; multiple probe examples may be averaged only while the state stays frozen. Evaluation targets never enter training, routing statistics, detector state or candidate selection within a run.

Two feedback tracks must remain separate:

- **Full information:** all predictions of the declared candidate set can be scored after the target arrives, with their evaluation cost counted. Hedge, full-information greedy and other methods receive the same feedback access. If an algorithm chooses not to use available feedback, that is part of the method.
- **Bandit:** only the selected action's outcome is revealed. Hidden rewards may be retained by the evaluator for oracle diagnostics but must not reach the learner. Computing all errors to normalize the observed reward violates this track. Use a reward scale fixed before the experiment, not the current hidden min/max.

Specify whether “learner” means a posterior over fixed methods or a trainable predictor. Learning method effectiveness can improve decisions even when methods themselves do not learn; it does not demonstrate representation transfer. Winner-conditioned Beta pseudo-counts in the legacy path are not to be described as calibrated task-reward posteriors.

**2. Use two substrates rather than forcing all five mechanisms everywhere**

| Substrate | What it can establish | Mechanisms |
|---|---|---|
| Bounded reward / method-selection simulator | Feedback, posterior/estimator adaptation, recurrence of arm quality, information acquisition | M1; M5 for evidence adaptation; other factors only where allocation of observations is explicitly modeled |
| Trainable scalar/linear learners, then MLP | Learning utility, actual interference/transfer, capacity allocation and retention | M2–M5; M1 is absent for a single predictor |

The headline random-score simulator cannot establish learning utility. A fixed reward table with learnable beliefs can test information value, but cannot establish shared representation transfer. The main trainable-learner factorial will normally have **four binary factors and 16 cells**. Use five factors/32 cells only if a genuinely relevant substrate supports method choice and all other mechanisms without inventing an artificial M1.

Regime identification and serving are explicit modules held fixed in initial causal comparisons. E10 later tests a common causal inferred-context module separately. Memory/interference models are controlled environmental/learner assumptions, not hidden additions to GAUSE.

**3. M1–M5: candidates, hypotheses and failure conditions**

| Mechanism | Initial candidates | Hypothesis and decisive controls | Failure conditions / evidence to record |
|---|---|---|---|
| M1 method selection | Bandit: ordinary TS and one discounted/windowed comparator; random and ε-greedy references. Full information: greedy running estimate and Hedge/fixed share. Add UCB/EXP3 only for a distinct unresolved hypothesis. | Discounting helps after real change but can destroy useful dormant evidence. Cross binary versus continuous reward treatment with feedback separately. Compare global-time and regime-visit clocks. | Stable/rare regimes; noisy rewards; delayed feedback; threshold objective versus magnitude objective. Measure regret against declared fixed/switching comparators, adaptation delay and posterior/estimate calibration where meaningful. |
| M2 training score | Competence-only; historical commitment score; affinity-only/bonus-only ablations at matched effective coefficients; estimated population gain per cost. Random/round-robin training references. | Better current prediction need not imply highest future training value. An affinity term helps only if it improves future served loss, retention or coverage at the same cost. | Noisy gain estimates, an already adequate server, delayed benefit, redundant learners, unequal learning speeds, expensive probing, wrong forecasts of future task demand. Oracle gains are diagnostic only. |
| M3 allocation rule | WTA; top-2; soft sampling over scores. Similarity sharing later only if positive transfer is verified. | Spreading a fixed budget helps when several useful capabilities can improve; WTA helps when interference or switching overhead dominates. | Small update blocks, rounding, wasted training of redundant experts, strong negative transfer, a single best generalist. Charge all backward passes and shared-data exposures. |
| M4 affinity update | Exact legacy unit/quality-weighted variants as named references; one fixed-share alternative. Adaptive rates only after a concrete rate hypothesis. | Share can reduce persistent dominance but weaken stable identity; its effect depends on M3 exploration and M5 triggers. | Nonwinning agents never updated, very rare regimes, overly large share, saturated scores, numerical underflow. Log odds, concentration, switching and eligibility are diagnostics. |
| M5 adaptation policy | None; periodic challenge reference; one evidence-triggered challenge policy. Split affinity softening from learner-state refresh in a small nested ablation. | Evidence-triggered revision can improve changed recurrence while leaving unchanged recurrence close to baseline. | False alarms, subtle drift, delayed labels, scarce probes, rare regimes, old concept returning later. Measure false alarms, detection delay, needless reassignment and lost historical competence. |

M4 answers the size/form of an affinity update. M5 answers when to invoke a separately specified response and what state may be reset. An always-on share rule and a trigger multiplying that same share rate are not two independent binary factors. The intervention table must list disabled or equivalent combinations before any run.

For M3, choose a divisible budget of B training microbatches per decision. WTA allocates all B to one learner; top-2 divides B; soft allocation samples B recipients from its probability vector. Every microbatch has fixed size. If learner sizes differ, match operation budgets or present a cost frontier. Dividing learning rates across K complete backward passes is not an acceptable compute match.

For M2 learning utility, start with an oracle in a tiny known simulator. Then use one inexpensive estimator, such as a moving estimate of actual improvement after training measured on a disjoint permitted training probe. Include the probe's cost and uncertainty; do not estimate unchosen learners' counterfactual gains for free. First-order gradient alignment can be an additional diagnostic: for a small step θ′=θ−h∇L_r(θ), the change on task s is approximately `−h ∇L_s(θ)ᵀ∇L_r(θ)`. This requires differentiability and a small step, and its gradients/probe memory must be paid for. It is not a full-system theorem or an obligatory new algorithm.

**4. Environment specification and unbiased controls**

Define generative parameters independently of the algorithm: regime count/frequency, recurrence schedule, drift time/magnitude, noise, task relatedness and learner capacity. Fix distributions before observing comparative outcomes. Every environment needs at least one setting where specialization should be unnecessary or harmful.

| PDF environment | Proposed isolation/control |
|---|---|
| E1 stationary distinct | Exogenous regime labels; trainable predictors and a method-bandit analogue. Compare identical tasks and one globally best method as nulls. |
| E2 unchanged recurrence | Dormancy durations varied independently of task difficulty; freeze the return probe before updates. Same-regime target function stays unchanged. |
| E3 abrupt drift | Change the target conditional on the same regime label; separate drift during activity from drift during dormancy. Do not reveal change times to the method. |
| E4 gradual drift | Smoothly vary a target parameter; include long stationary stretches to measure unnecessary adaptation. |
| E5 imbalance | Keep the macro objective explicit; include rare but important tasks and a frequency-weighted objective as a separately declared setting. |
| E6 heterogeneity | Vary initial competence, learning speed or capacity one at a time; charge unequal model costs. Randomly permute learner identities. |
| E7 positive transfer | Use shared trainable parameters and related target functions; verify actual cross-task improvement after one update. Add orthogonal and conflicting tasks with identical noise/budget. |
| E8 scarce capacity | Vary both N/R and total memory. Separate per-learner caps from total-system caps. Include slack capacity and matched-total-capacity baselines. |
| E9 noisy scores | Use a common probe sample for all experts; vary probe size/noise independently. Compare oracle competence only as a diagnostic ceiling. |
| E10 hidden/overlap | Route before the current target using only permitted x/history. Give the same context estimator to compared allocators. Keep label-given and label-free results separate. |
| E11 recurrence + drift | Mix unchanged and changed returns, with unknown change flags and independent drift magnitude. Retention must not be evaluated on obsolete targets alone. |
| E12 scarcity + transfer | Combine constrained total capacity with measured positive/negative transfer; include a shared-feature or generalist architecture under the same resource envelope. |

Use hard LRU storage as one transparent synthetic memory model, not as evidence about neural forgetting. Use ordinary SGD on shared parameters as a second substrate so interference is measured rather than defined by affinity. In tabular models, never set “competent” merely by belonging to top-K affinity and then use that definition as proof of learned competence.

For E7/E12, a concrete starting family is `y=xᵀw_r+noise`, x∈Rᵈ, with independently generated w_r whose pairwise angles control relatedness. Train actual linear predictors. A common conditional model or shared-feature model must be included where the architecture permits transfer; state exactly where regime identity enters its input. Parameter, optimizer and routing memory count toward total capacity. Fit the budget before comparing outcomes, not by resizing the losing model afterward.

**5. Strong simple baseline ladder**

1. A single regime-conditioned learner with slack capacity, to expose whether regime conditioning alone solves the problem.
2. A generalist with matched total trainable capacity and a shared conditional-feature alternative where appropriate. Report active compute separately from total stored parameters.
3. Balanced fixed assignment using only permitted task IDs, created causally as tasks first appear. Unlike independent random assignment, this avoids avoidable coverage holes. When N≥R, it needs no future reward oracle.
4. Random and round-robin allocation with equal capacity/training budgets.
5. Competence-only routing/allocation with a running mean or EMA, plus a stabilized/low-exploration version. Do not represent all learned routers by the existing cumulative `gate += q−constant` heuristic.
6. A small replay baseline for trainable learners, charging buffer memory and replay updates. The no-replay setting can be a declared track, but conclusions must stay within it.
7. Original variants and standardized v4-derived allocation, followed by shortlisted modifications.
8. Known-optimum assignment, known-change detector and true-gain policies as labeled oracle diagnostics. Give them no role in a fair deployable ranking.

Strong external algorithms can be added during publication evaluation. The mechanism study should already beat or explain ties with these simple controls before expanding its scope.

**6. A concrete first experiment: retained knowledge or recovery?**

Purpose: validate the evaluation contract and identify whether competitive allocation adds value beyond a trivial covering map. This is a falsification/diagnostic experiment, not a benchmark designed for GAUSE to win.

- Two regimes A/B, two linear learners, d=8 parameters per learner. Inputs are independent Gaussian vectors scaled by 1/√8; targets are xᵀw_r plus Gaussian noise with standard deviation 0.1. Normalize each w_r to norm √8. Save targets and streams generated by environment seeds 101–103.
- Five blocks of 200 rounds: A, B, A, B, A. Each round supplies a training microbatch of 8 examples. Use a common SGD learning rate chosen by a small single-learner stability check on separate development data; do not choose it from relative GAUSE wins.
- Two conditions share the same underlying draws: A returns unchanged, or A's target vector switches to a new orthogonal vector at the first return. The change flag is hidden from algorithms. The first return probe has 256 independently generated examples; evaluate it on frozen state, then begin the learning block.
- Four allocation rules: balanced fixed A→0/B→1; round-robin; competence-only; the CL-v4 score plus WTA and quality-weighted EG, **explicitly adapted to the common trainable-linear substrate**. This is a v4-derived mechanism comparison, not a reproduction of historical tabular numbers.
- Each round spends exactly one 8-example learner update. Every arm receives the same permitted post-target scoring budget on the same batch. Use a common causal serving rule based on prior observed per-regime errors; keep it fixed across allocation rules. No serving decision may use that round's target. Also report best-expert performance on evaluator-only probes to distinguish routing failure from lost knowledge.
- Proposed concrete settings for this pilot: quality `q=1/(1+MSE/1.01)`, using the generator's unit signal variance plus noise variance as a fixed scale; λ=0.5 and η=0.3 (the neural CL rule's R=2 rate). Initialize each affinity row as uniform plus `0.05*Uniform(0,1)`, then normalize, with a dedicated RNG. The common serving router chooses the smallest per-regime EMA of past pre-training loss, EMA rate 0.2, initial value 1.01; break ties with a separate seeded RNG. Update those EMAs only after recording the current prediction. Measure post-training winner quality on a separate eight-example training probe and charge that probe equally to every arm. A fixed-routing arm need not use all scores but has the same information and resource allowance. These settings are declared pilot defaults, not tuned winners.
- Use algorithm seeds 201 and 202 independently of environment seeds. This is 4×2×3×2=48 small runs. Six repeats within a condition are a pipeline pilot, not publication-level evidence.
- Record pre-update cumulative MSE, frozen return MSE, MSE after 1/5/20/50 updates, learned parameter states, per-task performance, update recipient counts and actual scoring/training costs.

The fixed balanced assignment is equivalent here to a task-indexed linear monolith with two parameter rows, so it is an unusually strong and informative simple control. GAUSE need not beat it. If it cannot recover equivalent behavior on unchanged recurrence, inspect allocation before adding mechanisms. On changed recurrence, compare recovery without conflating it with retention of the old function. No detector or fixed-share variant is added until this baseline diagnostic works.

**Pilot finish criteria:** identical environment/probe hashes across paired arms; exact update-budget equality; evaluator calls leave training state/RNG unchanged; a zero-learning configuration has unchanged weights; serving occurs before target access; fixed assignment preserves A during B training to numerical precision; the drifted return is distinguishable from unchanged recurrence; output can resume without duplicating records. A null GAUSE advantage is a valid outcome.

**7. M6 interactions and validation**

Use a paired factorial table with ±1 coding and estimate effects separately by environment family. For two modifications A/B and lower-is-better loss J, report the interaction contrast

\[
I_{AB}=J_{11}-J_{10}-J_{01}+J_{00}.
\]

In the PDF's table, 0.45−0.35−0.30+0.50=+0.30. This is a **positive loss interaction**, meaning antagonism relative to additive improvement. Calling it a “negative interaction” informally is understandable, but define the sign convention in results. The standard ±1 regression coefficient is this contrast divided by four for a 2×2 design; do not confuse the scales.

M6.1 uses contrasts from M6.2 runs, except for small preliminary pairs that justify keeping a candidate. All compatible cells include the reference combination. Reserve at least one theoretically motivated pair even if its components were not standalone winners. Do not run redundant “off” cells where a trigger disables another factor; report nested effects instead.

For M6.3, freeze the shortlist (at most three) and tuning budgets before opening new environment seeds, task orders, capacity ratios and drift/recurrence combinations. Give E11/E12 priority. Distinguish interpolation to new seeds from extrapolation to new parameters. Test both, without changing unrelated task features simultaneously in every comparison.

For M6.4, start with a small MLP, naive sequential training, matched-capacity monolith, balanced expert allocation, replay and a competent router. No artificial M1. Measure retained expert knowledge and router accuracy separately. Preserve task-incremental semantics when task IDs are supplied. Only after a convincing MLP result consider a CNN. The existing CIFAR default uses five disjoint 10-class tasks (50 classes); either call it a CIFAR-100 subset or explicitly use all 100 classes in a new protocol. Do not reuse its existing result as an untouched final benchmark.

**8. Metrics and statistical unit**

Primary: prequential served loss per prediction and cumulative loss. Report a declared comparator-specific regret only where the comparator's feedback, capacity and ability to learn are specified. A clairvoyant changing oracle is a diagnostic gap, not automatically attainable regret.

At each unchanged return: frozen pre-feedback loss and the difference from the loss at departure on a matched probe distribution. Under drift: evaluate both current-target performance and preserved old-target competence separately; discarding obsolete knowledge can be beneficial. Recovery cost is the area of excess current loss during a fixed H=50-update window, plus time to a prespecified threshold. Censor unrecovered runs instead of omitting them.

Also report macro and worst-regime loss; coverage fraction meeting a declared predictive threshold; positive/negative transfer relative to matched training-from-scratch controls; parameter/state bytes; training/scoring examples; approximate operations; wall time and peak process memory. Assignment occupancy, SI, switches and redundancy are diagnostics. Include probe/detector overhead in resource results.

Use environment seeds as independent experimental units. Within each environment, average algorithm-seed outcomes before estimating across-environment uncertainty, or use a hierarchical paired bootstrap. Keep the complete environment stream/probes paired across methods. Matching a single seed integer does not pair random draws after different call sequences.

Suggested progression: 3 environment×2 algorithm seeds for pipeline pilots, 10×3 for screening, and at least 20×3 for shortlisted CPU confirmation if interval precision warrants it. These are starting budgets, not a power guarantee. Estimate paired-difference variance in pilots, then set sample counts before confirmation. For a target 95% CI half-width h, `n≈(1.96 sΔ/h)²` is a planning approximation across independent environment means; use simulation/bootstrap for nonnormal or censored outcomes. Increase runs because precision is inadequate, not until p<0.05.

Report paired effect sizes in task units and 95% intervals. Bootstrap entire environment clusters, not individual timesteps. Use simultaneous intervals or multiplicity correction for predeclared confirmatory mechanism contrasts. Treat exploratory factorial comparisons as exploratory and confirm shortlisted effects on new environments. Do not silently drop failures, NaNs or timeouts.

**9. Proposed selection rules, to lock before comparative sweeps**

Use one primary aggregate: average served loss across predeclared environment families, with each family weighted equally. Normalize losses only using a scale fixed by the generator or a separate calibration set; publish the unnormalized family results too.

Provisional practical thresholds: require at least a 2% reduction relative to the strongest simple baseline's aggregate loss, with a paired 95% interval excluding zero improvement; allow at most a 2% relative degradation in unchanged-return loss and worst-regime loss, and at most 5% in drift recovery area. If a baseline denominator is near zero, use an absolute margin set from the task's noise/error scale before confirmation. Test these as noninferiority limits using intervals, not just means. These percentages are proposed tolerances for review, not facts established by the pilot.

All candidates must meet the same declared resource envelope. Do not trade an unreported memory increase for a small accuracy gain. If candidates are practically tied, prefer fewer states, fewer tuned parameters and lower measured overhead. If no candidate clears the baseline and guardrails, retain the simpler reference or report the failure; do not keep searching indefinitely for a favorable subset.

Limit tuning to the same total pilot compute per family, rather than the same number of configurations when their runtimes differ. Proposed first ceiling: 12 configurations per architecture, chosen on development data only; record failed trials and total cost. More parameters are a cost, not an entitlement to a larger search. Permit a Pareto-frontier report when adaptation and retention genuinely conflict; do not disguise the tradeoff in a newly tuned weighted score after seeing results.

**10. Infrastructure, runtime and completion gates**

Proposed modules: `environments`, `learners`, `feedback`, `serving`, `scores`, `allocators`, `affinity`, `adaptation`, `metrics`, `runner`, `analysis`. Tests must check information access and timing, not merely mirror equations. Include budget invariants, seed-zero reproducibility, evaluation noninterference, independent RNG, original-adapter trace equivalence, numerical limits, and a strong baseline's behavior in known toy cases.

Use immutable per-run configuration files and hashes. Every result records reference commit, research-code commit/hash and dirty patch if relevant, dependency versions, algorithm/environment seeds, split, resource budget, execution command and elapsed time. Save raw per-event metrics where needed for return/recovery analysis. Atomic checkpoints include learner, optimizer, router, detector, RNG states and stream position. Resume only a matching configuration hash; test resumed versus uninterrupted equivalence. Aggregate files must link to their constituent run IDs.

CPU first, using NumPy and then a small PyTorch MLP. Start with two independent worker processes and one numerical-library thread each; measure throughput before increasing toward four on the M2. Keep resources available for interactive work and avoid oversubscription. Do not equate eight logical cores with eightfold speedup. Use device selection `cpu/cuda/mps` only for learners that support it, record backend, and check numerical agreement within declared tolerances rather than promise identical results across devices.

The measured original-core throughput was 0.07149 s per 2,000 steps. The illustrative full five-factor design, 32 configurations×12 settings×20 environment seeds×3 algorithm seeds×10,000 steps, would take about 2.29 serial hours **at that particular core speed**. A four-factor design halves that count. Actual linear/neural training, detectors, probes and tuning need separate timings. Estimate the actual sweep as `sum(number of runs × measured seconds per run)` plus measured checkpoint/analysis overhead, then present it with variance-pilot results before launching it.

No real robot data, GPU or paid cloud account is needed for the first experiment or the controlled CPU study. MLP/CNN installation and timing are future work. After the CPU shortlist, provide an optional Colab script/notebook that installs pinned dependencies, verifies the dataset split, runs the same manifests and writes resumable outputs. GPU service availability and quotas must be checked at execution time; do not assume free unlimited access or initiate purchases.

| Stage | Work and finish criterion |
|---|---|
| Review checkpoint — current | D1/D2/D3 delivered, reference hashes intact, foundational choices explicitly presented. No complete framework or mechanism sweep claimed. |
| Baseline specification | One algorithm card per reference/candidate; math and code agree on every update, prior, score and observation; disputed claims scoped or withdrawn. |
| Common framework | Toy information/budget tests pass; two same-seed runs and a resumed run agree; all metadata and raw metrics are saved. |
| First pilot | 48-run baseline diagnostic completes; invariants hold; a measured runtime/variance report is presented for review. |
| Individual mechanisms | Each retained/rejected candidate has a hypothesis, matched comparison, uncertainty, resource cost and observed failure conditions. Null outcomes count as completion. |
| Interactions | All predeclared compatible cells complete; pairwise effects quantified without redundant reruns; interactions checked on new seeds. |
| Development validation | Shortlist tested once under the frozen protocol on new conditions, especially E11/E12, then a small MLP. Unsuccessful transfer is reported. |
| Selection and freeze | Declared criteria applied unchanged; choose v4, a limited variant, a simpler competitor or “insufficient evidence.” Archive exact manifests and limitations. No main-branch merge or v5 release without the user's approval. |

The next methodological decision is approval of the explicit baseline/evaluation contract and the small diagnostic above. Full theoretical development, publication tests and downstream control applications remain later stages.
