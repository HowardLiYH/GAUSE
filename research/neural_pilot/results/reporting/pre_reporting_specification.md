# Neural allocation go/no-go: final experimental specification

This is a bounded CPU screening study, not a GAUSE v5 or the full M1–M6 sweep. It follows the approved proposal in `../linear_pilot/NEXT_STAGE.md` and adds a strong adaptive matching baseline. Historical GAUSE and the completed linear pilot are preserved.

Machine-readable decisions precede reporting: `results/preflight/plan.json` defines the scientific preflight, `results/design_lock.json` fixes the design and source bytes before development selection, and `results/reporting/protocol_lock.json` fixes the selected configurations before reporting runs. Narrative details below explain these decisions; raw source snapshots are retained. An initial pre-report version was archived after correcting the dormant-update aggregation to exclude never-seen tasks. No generator, training rule or selection criterion changed, and its CPU use is charged to the same budget.

## Objective and distinctions

The question is whether GAUSE-style competition improves allocation when four tasks must share two neural learners. There are four distinct possible findings:

1. **Modularity:** a population beats a single shared network at matched total parameters.
2. **Specialization:** different learners acquire complementary useful functions.
3. **Adaptive assignment:** a changing assignment beats a strong static assignment.
4. **GAUSE-specific value:** the commitment/affinity system improves on a simpler adaptive assignment rule.

Evidence for an earlier item does not establish a later one. All task labels are provided; regime inference is outside this study.

## Data and environments

Let x be an eight-dimensional standard Gaussian vector. Each task r in {A,B,C,D} has a unit projection vector u_r and one of two target families. Write s = x^T u_r. The noiseless functions are

\[
g_0(s)=\frac{\sin(1.5s)}{\sqrt{(1-\exp(-4.5))/2}},\qquad
g_1(s)=\frac{|s|-\sqrt{2/\pi}}{\sqrt{1-2/\pi}}.
\]

Because s is standard normal, both functions have zero mean and unit variance. The denominator in the sine function follows from sin²(a)=(1-cos(2a))/2 and E[cos(c s)]=exp(-c²/2). For the absolute-value function, E|s|=sqrt(2/pi) and E[s²]=1, giving Var(|s|)=1-2/pi. These are analytical constants; no reporting data is used to normalize targets.

Observed targets are y=g_f(s)+epsilon, with independent epsilon ~ N(0,.1²). The zero predictor therefore has population risk 1.01, used as the public loss scale.

Each environment has two smooth tasks and two piecewise-linear tasks, randomly permuted across the public labels. Within each family, tasks use independently tilted directions cos(.25)u_f + sin(.25)v_r, where v_r is a random unit vector orthogonal to the family direction u_f. This supplies related tasks without telling the allocator their relationship. Family identities and generating directions are evaluator-only information.

There are nine blocks, A → B → C → D → A → B → C → D → A, with 100 rounds per block and 16 examples per minibatch. One condition leaves returning A unchanged. In the changed condition, A's projection becomes orthogonal to its original direction at block 4 (zero based), while its target family stays the same. That new target remains in later A blocks. Other tasks do not change. Thus the change tests revision of a function, not an artificial change in which activation family should be suitable.

Inputs, output noise, independent quality-probe batches, frozen noisy evaluation probes and noiseless diagnostic probes have separate RNG components. All arms share the same exogenous arrays for a given environment/condition. The two conditions share raw inputs and noise, with only the intended A target changing. Full stream hashes accompany every run.

## Models and exact trainable capacity

Append the four-entry task one-hot vector to x, giving z in R^12. A width-h model is

\[
f_\theta(z)=v^T\phi(Wz+b),\qquad W\in\mathbb R^{h\times12},\quad b,v\in\mathbb R^h.
\]

There is no output bias. Thus P(h)=12h+h+h=14h. Two width-16 learners have 2×224=448 trainable scalars; the width-32 monolith has 448. All parameters use float64, totaling 3,584 parameter bytes. SGD has no momentum or optimizer history.

- Homogeneous population: two tanh learners. Homogeneous monolith: 32 tanh units.
- Heterogeneous population: identity 0 uses tanh, identity 1 uses ReLU. Heterogeneous monolith: one shared layer with 16 tanh and 16 ReLU units and one shared scalar output.

Each model receives all inputs and the same task label. There are no artificial skill multipliers, privileged family indicators or average-skill penalties for the monolith. Heterogeneity is measured through learning outcomes. The monolith's W and v participate in all tasks; it is not a bank of disjoint task heads. Equal parameter counts do not imply identical expressiveness between modular and shared architectures.

Input weights use Gaussian initialization with standard deviation sqrt(2/(12+h)) for tanh rows and sqrt(2/12) for ReLU rows. Hidden biases start at zero; output weights have standard deviation 1/sqrt(h). All population arms share their initial model parameters. Initialization is tied to persistent learner identity rather than physical array order.

## Causal operation order and common serving

For each population, maintain C_(i,r), the EMA of each learner's **pre-update** task loss, initially 1.01. Before current targets are observed, choose the server

\[
j_t=\operatorname*{argmin}_i C_{i,r_t}.
\]

Exact ties use a seeded draw ordered by persistent learner identity. Both predictions are computed before revealing targets, and the selected prediction's minibatch MSE is the primary scored error. A single monolith supplies its sole causal prediction. Serving never receives the current target when choosing its prediction.

After observing y, compute each learner's pre-update loss ell_(i,t). Every population allocator receives both losses, even when it ignores them. Form quality q_(i,t)=1/(1+ell_(i,t)/1.01). Choose one update recipient, take one SGD step on the same minibatch, then evaluate the updated recipient on a separate 16-example quality batch. All arms pay for and receive that quality-probe allowance; only the V4-derived arm uses it for EG. No probe is an extra SGD update.

The serving EMA advances as C_(i,r_t)^+=(1-.2)C_(i,r_t)+.2 ell_(i,t). Other columns are unchanged. Matching may use this just-observed loss to assign **training**, after the public prediction has already been scored. No allocator sees frozen evaluation targets, true families, future observations or diagnostic gradients.

SGD uses the analytical gradient of minibatch MSE. With hidden vector a=phi(Wz+b), the chain rule gives output gradient a times the loss derivative, and hidden preactivation gradient equal to that derivative times v times phi'. The implementation is checked against central finite differences for tanh, ReLU and mixed networks. The globally shared learning rate is .1, selected using independent single-task development checks from {.01,.03,.1}. Gradient norms are clipped at 10 in every arm, with actual clipping counts reported.

## Six competing arms

### Fixed balanced assignment

Use learner identities (0,1,0,1) for (A,B,C,D). This is the straightforward first-fit/least-loaded assignment in the fixed arrival order. Each learner owns two tasks. There is no affinity update. Serving still uses the common EMA, not the assignment map.

### Development-selected fixed assignment

There are six labeled balanced maps: choose which two of four tasks belong to identity 0; identity 1 receives the rest. Select one map using separate development streams, then freeze it for all reporting environments. Hidden family permutations on fresh reporting streams remain unknown. This is a strong reusable static competitor, not an oracle best map selected on reporting outcomes. All six development candidates and their scores are retained.

### Competence-only allocation

Choose the learner with maximum current pre-update quality q after targets are revealed. This changes who learns, not who supplied the already-scored prediction. No affinity update is used.

### V4-derived commitment and affinity

Choose the learner maximizing

\[
S_{i,t}=q_{i,t}+\lambda\alpha_{i,r_t}
-\lambda\left(\max_s\alpha_{i,s}-\alpha_{i,r_t}\right).
\]

Initialize affinity rows from 1/4+.05U(0,1), then normalize. After SGD, let q_i^+ be the independent quality-probe score. Update only the winner's log-affinity row:

\[
\widetilde b_{i,r}=b_{i,r}+\eta q_i^+\mathbf1[r=r_t],\qquad
b_i^+=\widetilde b_i-\operatorname{LSE}(\widetilde b_i),
\]

where eta=.1(4²-4+1)/(4-1)=13/30. Stable log-sum-exp preserves stored log odds; no forgetting, reset or entropy floor is added. Lambda is selected on development data from {0,.125,.25,.5,1,1.5}, giving the same six-configuration allowance as fixed-map selection. The reporting configuration is therefore a **development-selected V4-derived rule**, not a claim about the historical default. Lambda zero is allowed; if selected, its affinity cannot affect training allocation and that negative mechanism evidence must be reported.

### Adaptive balanced matching with a switching penalty

This is the new strong, simple baseline. It retains a current ownership vector o=(o_A,o_B,o_C,o_D), initialized to the fixed map. Let M contain the six balanced maps. After observing the current losses, update the current-task column of C and choose

\[
o^+=\operatorname*{argmin}_{m\in M}
\left[\frac14\sum_{r=1}^4 C_{m_r,r}^+
+\frac{\tau}{4}\sum_{r=1}^4\mathbf1[m_r\ne o_r]\right].
\]

Then train learner o^+_(r_t). The first term estimates compatibility from causally observed prediction losses; the second charges for disrupting established ownership. Every map assigns two tasks to each learner, discouraging one learner from taking over all tasks. This is a regularizing assignment constraint, not a claim that a neural model literally has two memory slots.

The previous map is among the candidates. Therefore a new map can be selected only when its estimated average loss improvement covers the switching cost. More precisely, for a changed map m, Cbar(o)-Cbar(m) >= tau H(m,o)/4; a strict improvement is required when the old map ties for the minimum. This gives an interpretable hysteresis threshold without EG or specialization probabilities. It does not guarantee future performance, because dormant-task EMA values can be stale.

Only six map costs are evaluated per step. C is already available to the common server; extra state is a four-entry ownership vector. There are no extra model evaluations, gradients, training examples or learned gating parameters. Select tau from {0,.01,.03,.1,.3,1} using the same development allowance. This comparator tests whether adaptive assignment and protection suffice without GAUSE's particular affinity dynamics.

### Shared monolith

The width-32 network updates its full shared parameter vector on each round and serves its single output. It receives the same task label, input/target stream, 900 update opportunities and 16-example gradient minibatches. It is the total-capacity control, not an exact operation-count match to a single updated width-16 expert.

## Feedback, state and computational resources

All populations have exactly the same model-scoring, gradient and quality-probe allowances. The monolith has the same 448 trainable parameters and gradient-example allowance; a width-32 backward pass costs more than updating one width-16 learner. Population pre-scoring computes 2×16 hidden units, and monolith pre-scoring computes 32, but winner-only quality probes and gradients differ in width. Report forward multiplication counts and a backward multiplication proxy separately from measured CPU/wall times. These proxies exclude activation implementation costs, Python dispatch and memory operations; they are not exact hardware FLOPs.

The persistent numeric-state ceiling is 4,000 bytes, including parameters, EMAs, affinity reserve, owner map and counters. Populations use 3,888 bytes and the monolith 3,880; unused baseline arrays are reserved to keep the allowance consistent. Python objects, generated streams, output traces and diagnostic buffers are extra and measured through process peak RSS. No learned optimizer or serving-gate parameters are hidden from the 448-count budget.

Per reporting run: 900 SGD updates and 14,400 gradient examples. Each population pre-scores 28,800 learner-examples and makes 14,400 post-update quality predictions. Its monolith counterpart pre-scores 14,400 wider-model examples and makes 14,400 wider-model quality predictions. No replay or task-specific extra training is used.

Eight representative full-diagnostic runs are profiled before reporting. A conservative estimate reserves four times the slowest profiled per-run CPU cost for all development and reporting jobs. The total ceiling is 7,200 CPU-seconds, including retained preliminary profiling/development runs. Dispatch uses two workers with one numerical thread each and checks the budget between pairs. CPU time and wall time are reported separately. No cloud or GPU is used.

## Development and reporting separation

| Role | Seeds / count |
|---|---|
| Learnability and capability preflight | Environments 9101–9103; initialization 3301 |
| Representative profiling | Environment 9301; initialization 3501; 8 runs |
| Configuration selection | Environments 9201–9202; initialization 3401; both conditions; 144 runs |
| Reporting | Environments 1101–1103; initializations 2201–2202; both conditions and architectures; 144 runs |

The three tunable allocation arms receive six configurations each, selected independently per architecture by mean pre-update MSE over both return conditions and both development environments. Fixed, competence-only and monolith have no allocation hyperparameter search. The common learning-rate check is separate and applies equally. Unused tuning allowances are not manufactured into artificial experiments.

The task generator was not revised after preflight: all models/families met the predefined learnability condition, both monolith architectures showed interference, and heterogeneous capability differences crossed over by family on all three preflight environments. Reproducing development after the diagnostic aggregation correction must preserve training metrics exactly; selection is not changed to chase a favorable reporting result.

## Measurements and mechanism diagnostics

- **Primary:** mean and cumulative pre-update minibatch MSE over 900 rounds.
- **Frozen probes:** at the start of each block and after 1,5,20,50,100 updates, evaluate all learners on independent 256-example probes for original A, B, C, D and changed A. Record the full competence matrix, current served task errors, model parameters and assignment state. Evaluations never update training state.
- **Retention:** zero-shot return loss on tasks whose targets are unchanged. In changed-A runs, exclude A returns from this unchanged-target metric. Separately report B/C/D performance after the first changed-A block.
- **Recovery:** all returning-task losses at 0/1/5/20/50/100 updates, especially the first changed A. High zero-shot error on a new target is distinguished from forgetting the old target.
- **Assignments:** every training recipient, last recipient per task, matching/fixed ownership maps, affine state, switching counts and final grouping relative to evaluator-only family identities.
- **Destructive updates and transfer:** use a separate fixed noiseless 32-example diagnostic probe per target. Evaluate before and after each SGD update. Hold the pre-update serving choice fixed to isolate the effect of changing parameters. A positive loss change is local damage; a negative change is local positive transfer. Summaries include only previously observed, currently inactive tasks. The raw per-task delta arrays also retain never-seen tasks so the eligibility mask can be independently checked. These are empirical local changes, not a counterfactual claim about the full future trajectory.
- **Gradient alignment:** at frozen checkpoints, calculate task gradients using diagnostic data and store pairwise cosine similarities for each learner. Positive alignment indicates a locally compatible descent direction; negative alignment indicates local conflict. Actual measured loss changes remain the direct outcome evidence. These diagnostic gradients are never used to allocate or train.
- **Lock-in diagnostic:** report the longest within-block streak where the training recipient's held-out current-task diagnostic loss exceeds the alternative by .1. This is a persistent-competence-mismatch proxy, not proof that changing recipients would improve system retention. Interpret it together with dormant-task damage and recovery.
- **Serving ties:** record tie counts and the expected pre-update loss under uniform selection among exact ties. This counterfactual isolates finite tie-draw effects without changing the training trajectory. Stable identity-based tie ordering makes a pure learner-array permutation leave predictions and updates unchanged.

All 54 checkpoint events per reporting run are retained. Full weights are stored at those checkpoints, rather than redundantly at every round; per-round allocation, loss and diagnostic traces plus deterministic seeds/source permit replay. Block checkpoints permit exact interrupted-run resumption. Source/config/stream identities are checked before reuse.

## Predefined go/no-go and uncertainty

The provisional practical threshold is a 10% reduction in mean pre-update MSE. Within an architecture, positive screening evidence requires this improvement against **each** of fixed, development-selected fixed, adaptive matching and competence-only allocation, in both return conditions, with improvement in at least two of three environment means per comparison.

Protection is assessed jointly: unchanged-target zero-shot return loss and B/C/D performance after returning A must not be worse by more than max(.01 absolute, 10% of the comparator) in any reporting environment. A gain obtained by sacrificing dormant capabilities fails this screen. The monolith is reported separately to distinguish capacity/modularity from assignment gains; beating it alone is insufficient.

Negative screening evidence is at least 10% primary mean harm versus a strong fixed or adaptive baseline, with harm in at least two of three environments. Other outcomes are inconclusive for the GAUSE-specific claim. These labels guide the next small experiment; they are not universal claims of superiority, inferiority or equivalence.

Average the two initialization seeds within each environment before uncertainty calculations. Show every environment's paired difference and enumerate the 27 resamples of three environment clusters for a descriptive percentile interval. Three environments provide fragile uncertainty estimates; six initializations, 54 checkpoints and 900 rounds are not independent environmental replications. There are multiple comparisons and no confirmatory significance claims. Diagnostics are exploratory explanations, not new post-hoc success criteria.

The stage ends after analysis and publication of positive, negative and inconclusive evidence. The user separately authorized pushing the completed work to GitHub main after checks. That authorization does not extend to a new GAUSE version, full M1–M6 sweeps, world-model/control applications or paid compute.
