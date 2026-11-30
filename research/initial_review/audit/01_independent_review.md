**D1 — Independent assessment of the GAUSE mechanism-investigation plan**

Date: 29 November 2026. Reference: `HowardLiYH/GAUSE`, commit `68882617cebdcf480d1320eb6bc227961e9f2b9c`. Plan: `/Users/yuhaoli/Desktop/Mechanism-Investigation.pdf`, 17 pages.

**Verdict: approve with specific modifications, including substantive prerequisites.**

The valuable question is how scarce training and memory should be allocated when tasks recur, change and share information. GAUSE is one candidate mechanism for answering that question. The study should be allowed to conclude that balanced fixed assignment, replay, a simple router or a generalist is preferable.

The current PDF is a strong investigation outline, but it is not yet an executable protocol. Its proposed five factors are not independent; “original GAUSE” denotes several different implementations; some evidence measures organization rather than prediction; and the retention argument makes assumptions about destructive updates that do not follow from reward dependence alone. These problems warrant the discussion checkpoint requested in section 3 of the pasted instructions. Preliminary diagnostics are appropriate; implementing the full architecture now would embed unresolved scientific choices.

**Assessment against the ten requested questions**

| Question | Independent assessment |
|---|---|
| 1. Mechanisms before applications? | Yes. Resolve the object being tested and the outcome it should improve before adding world models or control. Do not defer foundational theorem checks until after selection. |
| 2. Five mechanisms complete and independent? | Useful organization, incomplete as a system description. Serving/inference routing, the learner's memory model, available feedback and regime inference are additional design choices. M2 produces scores; M3 converts scores into training allocations. They interact by construction. |
| 3. Alternatives mathematically justified? | EG, discounting and fixed share have sound component interpretations under stated conditions. Their population-level benefits remain hypotheses. The learning-utility score needs an objective, an observable estimator and an accounting of its cost. |
| 4. M1–M6 rigorous? | Potentially, after specifying contracts, matched baselines, seed hierarchies and decision rules. One-factor experiments alone can eliminate components whose value appears only in combinations. |
| 5. Environments unbiased? | Not automatically. Exclusive method champions, affinity-defined competence and forced LRU eviction build in advantages for partitioning. Include transfer, slack capacity, balanced fixed routing and no-specialization-needed settings. |
| 6. Missing baselines/theory/failures? | Matched-total-capacity generalists; balanced causal fixed allocation; useful full-information routers; replay and shared-feature learners; stale assignments versus stale learner knowledge; measurement and feedback costs; counterexamples to universal retention claims. |
| 7. Prior art? | Most individual proposals are established: fixed share, nonstationary bandits, learning-progress curricula, expert routing and drift detection. Recent work also addresses retention versus adaptation directly. A novel combination is not established merely by combining five known choices. |
| 8. More principled approach? | Start with constrained future population loss. Treat training allocation as a sequential decision problem whose actions change learner states. Use simple utility proxies and preservation controls before inventing a large score with many coefficients. |
| 9. CPU feasible? | The controlled tabular/linear study is feasible on this M2/16 GB machine. A small MLP pilot is plausible. The full workload needs measured pilots of the actual learners; the existing core's speed does not predict CNN cost. |
| 10. Contribution potential? | Yes, as a falsifiable allocation study identifying when protection, reuse and adaptation help. Evidence is currently insufficient for either a new v5 algorithm claim or universal reward-independence principle. |

**The most important corrections**

**1. Preserve multiple historical variants explicitly; do not pretend one already exists.**

The paper uses a centered affinity bonus and a unit-reward EG update. The core class uses a piecewise primary-niche bonus/penalty and updates the winner's method belief with success 1. The continual-learning experiments use an affinity bonus plus commitment penalty and quality-weighted EG. The method-specialization script uses categorical preferences over methods instead of Thompson sampling. The unified headline pipeline has random competence scores and no trainable task predictor.

These are algorithmic differences. Define named, frozen reference adapters for the variants actually supporting the corresponding claims. For the new recurrence study, I recommend using the **existing continual-learning variant as the historical comparison**, because it is the source of the relevant retention claims, alongside a separately named, explicitly corrected experimental specification. Never silently relabel repaired behavior as historical v4. See D2 for source evidence and D3 for the proposed specification.

**2. Separate prediction from training.**

The system must decide which prediction to serve before observing its target. After the target arrives, it may score available predictions and decide where to spend training effort. Selecting a winner using the current realized errors and then counting that winner's error as a prospective prediction gives access to the answer during selection.

This distinction also clarifies M2. A competent learner can be the best server while another learner receives training. Affinity is a learned preference over regimes, not automatically an estimate of competence, learning value, or a probability distribution over which learner should serve a regime.

**3. Move expected learning utility to M2, but correct its meaning.**

The PDF's page-10 example has A improve from 95% to 96%, and B from 70% to 85%. It correctly distinguishes current competence from individual progress. It does not establish that B should receive training.

If the population serves its best learner on this single task, its accuracy starts at 95%. Training A raises system accuracy to 96%; training B leaves it at 95%. B's 15-point individual improvement has zero immediate effect on this population objective. B may nevertheless be valuable for future coverage, resilience or avoiding interference on A's other tasks—but those benefits must be represented and tested.

Use **expected reduction in future population loss per unit of training cost**, not just individual loss reduction. Begin with a tiny known-dynamics diagnostic in which this quantity can be enumerated. Treat the omniscient choice as an oracle, then test estimators that use only available observations.

**4. Split retention failure into mechanisms that can be distinguished.**

A dormant task can fail because its expert forgot, the router selects the wrong expert, its method beliefs became obsolete, or the task's identity was inferred incorrectly. An affinity change cannot necessarily repair a stale predictor. A predictor reset cannot necessarily repair wrong routing.

For M5, compare: no trigger; a trigger that only reopens allocation; a trigger that only refreshes stale learner state; and the combined response where justified. The existing staleness experiment simultaneously resets beliefs and softens affinity, so it cannot identify which intervention caused the benefit. Do not interpret elapsed inactivity as evidence of drift: unchanged and changed dormant tasks are observationally indistinguishable until new evidence or side information arrives.

**5. Make matched budgets multidimensional.**

The population has N experts; the current monolith commonly has one expert of the same size. That comparison studies the benefit of more total capacity as well as allocation. Preserve it as a capacity-scaling reference, but add a monolith with matched total trainable capacity and compare complete memory, including optimizer state, affinity tables, gates, detector state and replay.

Equal numbers of gradient steps do not guarantee equal cost when model sizes differ. Scaling each of K gradients by 1/K does not reduce the cost of computing those gradients. Count training examples, approximate operations, scoring/probing evaluations, parameter bytes and measured runtime. Report performance–cost curves when exact simultaneous matching is impossible.

**6. Narrow the theoretical claim before using it to choose mechanisms.**

Under an LRU store, enough distinct foreign updates can evict a dormant task. Under multiplicative interference, sufficiently much cumulative damage can erase it. Neither fact establishes that every reward-driven router must produce these damaging updates, or that every reward-independent map prevents them.

A reward-sensitive router can keep sending other tasks to other experts while the dormant expert idles. Conversely, a fixed map may put multiple incompatible tasks on the same capacity-one expert. The defensible condition concerns **the damaging updates received by the representation that stores the task**, together with successful retrieval. D2 gives the precise version and simple counterexamples.

**7. Retain the factorial idea conditionally.**

Use 32 configurations only if the five binary choices are valid, distinct and meaningful in the same architecture. In a neural learner without M1, there are at most 16 combinations of four binary factors. A trigger and the response it activates can require a nested design. A fixed-share rate that is itself controlled by the trigger is not an independent “always-on fixed share” factor.

Screen plausible interactions early, especially M2×M3 and M1×M5. A candidate can be retained for an interaction hypothesis even if it is not the best standalone component. Estimate M6.1 interactions from the same compatible factorial runs used for M6.2.

**8. Treat M6.3 and M6.4 as development validation.**

Selection using held-out development environments is legitimate. It uses up those environments for algorithm selection. Neither new seeds nor calling data “held out” restores an untouched final benchmark after its results influence the method. Existing permuted-digits and CIFAR experiments are already development evidence in this project. Reserve new final evaluation conditions after the protocol is frozen.

**Literature and novelty assessment**

The references below are primary research or authoritative primary surveys, checked for this review. They support a map of relevant ideas, not a claim that every closest competitor has been exhaustively reproduced.

| Area | Relevant source and consequence for GAUSE |
|---|---|
| EG / multiplicative weights | [Arora, Hazan & Kale, 2012](https://theoryofcomputing.org/articles/v008a006/). EG is established. A bound for an expert-weighting game does not directly bound GAUSE's prediction loss. |
| Switching experts / fixed share | [Herbster & Warmuth, 1998](https://link.springer.com/article/10.1023/A:1007424614876); [Mourtada & Maillard, 2017](https://proceedings.mlr.press/v76/mourtada17a.html), whose Corollary 11 gives the uniform-share update. This is an established comparator, not a new mechanism by itself. |
| Thompson sampling | [Russo et al., 2018](https://web.stanford.edu/~bvr/pubs/TS_Tutorial_FnT.pdf). The probabilistic observation model matters. Positive-only winner reinforcement is not ordinary Bernoulli reward inference. |
| Nonstationary bandits | [Garivier & Moulines](https://arxiv.org/abs/0805.3415). Discounted and windowed confidence methods are appropriate comparators under changing arm rewards; their assumptions need not match learning-induced changes. |
| Learning progress | [Graves et al., 2017](https://proceedings.mlr.press/v70/graves17a.html). Curriculum selection using progress signals predates this proposal. GAUSE must distinguish choosing training recipients from choosing training examples and justify a population objective. |
| Learners as improving arms | [Metelli et al., 2022](https://proceedings.mlr.press/v162/metelli22a.html); [Fiandri et al., 2026](https://proceedings.mlr.press/v300/fiandri26a.html). Rising-bandit models explicitly let choices improve as they receive pulls. Monotone learning assumptions fail under interference and drift, so this is a useful diagnostic model, not a complete theory of GAUSE. |
| Drift detection | [Bifet & Gavaldà, 2007](https://doi.org/10.1137/1.9781611972771.42). Adaptive windows separate detecting change from revising a learner. Detection delay and false alarms must be measured; detector guarantees depend on the monitored process. |
| Lifelong experts | [Aljundi, Chakravarty & Tuytelaars, 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Aljundi_Expert_Gate_Lifelong_CVPR_2017_paper.html). Routing among retained experts and exploiting related tasks are established ideas; unrestricted network growth differs from GAUSE's proposed fixed budget. |
| Strong simple retention baseline | [Chaudhry et al., 2019](https://arxiv.org/abs/1902.10486). Small replay buffers can be strong. Test replay with its memory and training charged rather than comparing only to naive sequential training. |
| MoE theory | [Li et al., ICLR 2025](https://arxiv.org/html/2406.16437v2). Their convergence result studies a particular overparameterized linear task model and gate update. It does not establish a universal equivalence between freezing and reward independence for arbitrary routers. |
| Drift-aware continual memory | [Ashrafee et al., 2025/2026](https://arxiv.org/abs/2507.02310). Updating obsolete memory under concept drift is already directly investigated. The proposal needs a sharper contribution than adding a detector to retention. |
| Router versus expert drift | [SAME, ICML 2026](https://proceedings.mlr.press/v306/xie26v.html). Separates changing expert selection from expert overwriting and controls updates. Its large-model setting is not a suitable first CPU benchmark, but it is relevant prior art. |
| Retention versus adaptation objective | [Lanzillotta et al., 2026 preprint](https://arxiv.org/abs/2607.05609). Directly studies when retaining history helps or harms lifelong error. Its proposed objective and analysis make a broad novelty claim about the retention/adaptation tradeoff especially untenable. |

These sources suggest a narrower possible contribution: **a resource-accounted comparison of training allocation and capability protection, showing when a small competitive-affinity mechanism adds value over balanced assignment, replay and adaptive routing under recurrence and drift.** A useful result could be a reliable boundary of failure or an explanation that a simpler algorithm dominates. A large table of combinations alone would be an engineering study, not sufficient evidence of a new principle.

**A more principled formulation**

Let the population state be Θ (all learner parameters and memory), let H_t be information available before predicting at time t, and let b_t=(b_1t,…,b_Nt) allocate a fixed training budget B. The serving policy chooses a prediction using H_t. Training changes Θ after feedback. The primary objective is expected cumulative served loss:

\[
\min_{\pi_{\rm serve},\pi_{\rm train}}
\mathbb E\!\left[\sum_{t=1}^{T}\ell(\hat y_t,y_t)\right],
\quad \sum_i b_{it}\le B,
\quad \operatorname{memory}(\Theta_t,\text{router, buffers})\le M.
\]

Here B is a defined computational allowance, not an arbitrary sum of learning rates; M is total memory. Also report macro/worst-regime loss to expose a low average achieved by ignoring rare regimes. The expectation includes environmental and algorithm randomness.

For one candidate training action, a useful conceptual score is the expected reduction of future population loss divided by its cost. Computing that value exactly is generally expensive and requires assumptions about future demand. Start with simple proxies, verify their bias and failure cases, and charge probing cost. Keep current serving competence separate from this training objective.

This formulation does not make a full reinforcement-learning solution necessary. It makes the simpler heuristics falsifiable: each should approximate a clearly specified value rather than merely increasing specialization.

**Prioritized execution and review decision**

1. **Resolve the baseline and theory scope.** Approve a named historical CL reference and the separate corrected contract in D3. Keep all old results immutable. Correct claims in a research errata document before editing paper claims.
2. **Build only the common experimental core.** Verify feedback masking, pre-update scoring, budget accounting, independent RNG and traceability. A no-affinity learner must work before any GAUSE modification.
3. **Run the first matched-budget recurrence diagnostic.** Compare fixed balanced routing, competence routing and the historical/corrected affinity rules on unchanged versus changed recurrence. This tests whether there is an allocation problem left for GAUSE to solve.
4. **Run M1–M5 plus predeclared interactions.** Use at most a few justified candidates at a time; do not implement every bandit and drift detector in the PDF.
5. **Run compatible factorial combinations and held-out development.** Only after runtime/variance pilots and methodology review. Reject unnecessary factors; explicitly retain null and negative results.
6. **Transfer the shortlist to a small MLP.** Separate routing failure from learner forgetting and count all model/probe costs. CNN follows only if the simpler evidence warrants it.
7. **Select and freeze, or retain v4.** A version change requires robust gains over simple baselines under the declared budget, rather than wins over a weak monolith. If those gains do not appear, finish with a negative result and a simpler recommendation.

This review approves the direction. It does not approve the current theoretical claims, validate historical task-performance numbers, or establish that a more complicated GAUSE is needed.
