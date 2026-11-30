**D2 — Preliminary mathematical and implementation audit**

Frozen repository: [commit 68882617cebdcf480d1320eb6bc227961e9f2b9c](https://github.com/HowardLiYH/GAUSE/tree/68882617cebdcf480d1320eb6bc227961e9f2b9c). The adjacent manifest hashes all 316 tracked files. All original tracked bytes remained unchanged after the diagnostics.

**What was reviewed**

The review mapped the repository, inspected the core population and method-selector implementations, affinity helpers, headline and method-specialization pipelines, capacity/recurrence/drift/routing/latent/neural experiment paths, relevant real-data controls, tests, reproducibility instructions, mathematical source and existing audit reports. Selected saved JSON outputs were checked against the narrative. The full historical experiment suite was not rerun, data provenance was not independently re-certified, and every legacy script was not line-by-line verified. This is a preliminary audit of the claims and pathways needed for the proposed study, not a certification of the entire repository.

All **17 pages** of the attached PDF were visually inspected. OCR was used to assist navigation because most prose was embedded as images; equations and tables were checked against page images.

| Pages | Material inspected and disposition |
|---|---|
| 1 | Research framing and motivation; retained |
| 2–3 | Mathematical/algorithm checklists; consolidated into invariants, signal semantics, objective, implementation equivalence and scoped guarantees |
| 3–5 | M1 candidate table, discounted Beta equations, binary-vs-continuous example and feedback table; clocks and observation model require specification |
| 5–6 | M2 scores and six alternatives; coefficient equivalence and population utility need correction |
| 7 | M3 WTA/top-K/soft/sharing; equal update weights are not equal computational cost |
| 8–9 | EG closed form and fixed-share proposal; initial state, win weighting, update clock and finite precision qualify the claims |
| 9–11 | M5 and learning-gain example; utility moved to M2, trigger/response separated |
| 11–12 | E1–E12 and metric priorities; retained with objective, capacity and feedback controls |
| 13–14 | Interaction table and 32-configuration diagram; factorial conditional on compatible factors; loss interaction sign clarified |
| 14–16 | Held-out table, neural architecture illustration and stage diagram; development validation distinguished from final testing |
| 17 | Stage summary and open questions; no forced v5 or downstream application |

**The repository has canonical EG, but not a single canonical complete algorithm**

| Variant | Selection / training / affinity behavior | Evidence in frozen source |
|---|---|---|
| Main-paper algorithm | Thompson sampling; score q+λ(α−1/R); add shaped reward only to positive Beta count; unit EG | `paper/main.tex`, lines 272–327 |
| Core population | ε exploration plus TS; piecewise primary-niche score; winner gets success 1; unit EG | `src/agents/niche_population.py`, lines 109–145, 175–192, 310–341 |
| Headline pipeline | IID Gaussian competence draws; no method learner; centered affinity score; unit EG | `experiments/exp_unified_pipeline.py`, lines 120–185 |
| Method-specialization pipeline | Sampling categorical method preferences; fixed hand-specified reward affinities plus noise; EG over methods | `experiments/exp_method_specialization.py`, lines 135–240 |
| Continual tabular experiments | Per-regime Beta method state; capacity/interference rules; commitment score; thresholded quality updates; quality-weighted EG | `experiments/exp_nonstationary_capacity.py`, class `StoreAgent` and `run` |
| Neural experiments | No M1; score experts using training accuracy; commitment score; winner SGD; post-training quality-weighted EG | `experiments/exp_function_approx_cl.py`, lines 149–198; `exp_split_cifar_cl.py`, lines 146–191 |
| Explainer | Quality-weighted EG; prose describes success/failure belief updates | `paper/gause_explainer.tex`, lines 612–654 |

The variants can be scientifically useful, but their results answer different questions. The PDF's “current” commitment score describes the CL variant, not the main paper's displayed algorithm or core class.

**Reproducible findings and corrections**

1. **Outcome semantics, high priority.** The [core winner update](https://github.com/HowardLiYH/GAUSE/blob/68882617cebdcf480d1320eb6bc227961e9f2b9c/src/agents/niche_population.py#L145) always calls `update(1.0)`. With one method and one learner, 100 steps of reward zero produced Beta(102,2), mean 0.98077. This is reinforcement of winning, not a calibrated posterior for task success. If “probability of winning” were intended, omitting losses and changes in competitors still needs justification. Selecting observations after observing who wins also introduces outcome-dependent filtering; ordinary bandit inference assumes a different observation process.

2. **Prior mismatch, reproduced.** [MethodBelief](https://github.com/HowardLiYH/GAUSE/blob/68882617cebdcf480d1320eb6bc227961e9f2b9c/src/agents/method_selector.py#L42) initializes successes=failures=1 and adds another 1 in its properties: Beta(2,2). The main algorithm initializes Beta(1,1). Both are valid priors; they are different algorithms and should not be conflated.

3. **Seed-zero bug, reproduced.** [Population construction](https://github.com/HowardLiYH/GAUSE/blob/68882617cebdcf480d1320eb6bc227961e9f2b9c/src/agents/niche_population.py#L291) uses `if seed else None`. Seed 0 therefore does not seed child agents deterministically. Proposed correction in the future research implementation: `if seed is not None`, with separate seed streams for environment, allocation, learner, probes and evaluation.

4. **Competition scores produce different winners.** For two regimes, affinities A=(0.6,0.4), B=(0.3,0.7), current regime 0, qualities (0.5,0.7), λ=0.3: paper scores are (0.53,0.64), selecting B. Core scores are (0.68,0.637), selecting A. CL scores are (0.68,0.67), also selecting A. This is not a harmless notation change.

5. **Headline performance is constructed from SI.** [The unified pipeline](https://github.com/HowardLiYH/GAUSE/blob/68882617cebdcf480d1320eb6bc227961e9f2b9c/experiments/exp_unified_pipeline.py#L221) computes domain metrics as a base value plus/minus `0.4*(SI−0.25)` plus noise. Its competition uses random scores rather than predictions on the listed datasets. These outputs cannot independently validate the hypothesis that specialization helps prediction. The README warns about another illustrative script, `exp_task_performance.py`; that warning does not fix the provenance of this pipeline. Preserve both as historical illustrative outputs and separate them from task evidence. `exp_method_specialization.py` also evaluates a supplied reward table, not the actual domain datasets; later real-data scripts are distinct evidence.

6. **Reactivation is evaluated after adaptation in key experiments.** The [MLP loop](https://github.com/HowardLiYH/GAUSE/blob/68882617cebdcf480d1320eb6bc227961e9f2b9c/experiments/exp_function_approx_cl.py#L173) trains the winner before testing. CIFAR follows the same order. The tabular recurrence loop updates beliefs and then samples the served prediction using that step's errors. These metrics can measure post-update recovery; they are not zero-shot retention. The gas-data online loop does use prediction-before-update, so this criticism should not be generalized to every experiment.

7. **Capacity and information differ.** Neural monolith has one 2,410-parameter MLP; E experts have E times that learner capacity, plus routing state. GAUSE scores every expert, whereas the comparison gate learns from the routed expert. Equal expert counts match some population comparisons, but equal learning opportunities, scoring cost and total capacity are not established globally. Tabular K-per-learner comparisons similarly give a population NK slots versus a K-slot monolith. Some random/diversity branches update multiple learners. Include these differences in an explicit resource ledger.

8. **Evaluation randomness changes training.** In the MLP loop, competition minibatches, training samples and test batches consume one generator. Changing the number of evaluations changes subsequent training draws; E=1 variants can therefore differ even when they nominally train the same single model. Isolate RNG and use common probe minibatches for expert comparisons. Repeated trials generally vary algorithm seed on a fixed environment seed, so reported uncertainty does not establish robustness across environments.

9. **Post-outcome routing affects label-free evidence.** `exp_latent_regime.py` uses the current error vector to select the winner, then reports that selected prediction's error. That is an informed post-outcome selector. It does not establish a causal router that can identify the best expert before the target is known. “No explicit regime label” is also not equivalent to standard class-incremental learning.

10. **Theory and documentation have diverged.** The main paper disclaims transfer of Hedge regret to the full system; README and older reports make broader statements. `src/theory/propositions.py` asserts a unique stable specialization equilibrium and returns hand-set approximations such as 0.9. Those functions are not proofs. The explainer's “constant effective rate” should mean a constant increment in log odds, not a state-independent change in affinity probability.

11. **Compute comparisons need measurement.** `experiments/benchmark_costs.py` measures the core but supplies simulated times/memory for several other methods. Its “inference” loop calls `run_iteration`, which includes learning. Those numbers are not an empirical end-to-end speed comparison.

12. **Test scope is limited.** `tests/test_core.py` is globally skipped as legacy; EG tests mainly validate component mechanics. The existing drift test checks the reset operation, not its false alarms, causal benefit or matched-budget comparison. The reproduction instruction `exp_unified_pipeline.py --update-rule ...` is not consumed by that script's current `main`; a command that runs successfully need not select the documented variant. No upstream pytest pass is claimed here.

The repository also deserves credit for reporting negative results: the gas-data study, lack of a universal advantage over a regime-conditioned monolith, and failure under overlapping latent regimes. Preserve these findings. They motivate stronger controls rather than erasing the project.

**Mathematical verification: what EG actually guarantees**

Let a=(a₁,…,a_R) be one learner's affinities, with a_j>0 and sum a_j=1. Let r be the regime reinforced on this update, η a finite learning rate, and g the reward multiplier (1 for core EG, q in the CL variant). Write c=exp(ηg)>0. The update is

\[
Z=\sum_j a_j\exp(\eta g\mathbf 1[j=r])=1+a_r(c-1),
\qquad a'_j=\frac{a_j\exp(\eta g\mathbf1[j=r])}{Z}.
\]

Z is positive because it is a sum of positive terms. Every a′_j is positive in exact arithmetic, and summing the numerators gives Z, so sum a′_j=1. These are simplex properties, not task-performance guarantees.

For a nonwinning coordinate s, normalization cancels in the ratio:

\[
\frac{a'_r}{a'_s}=\frac{a_rc/Z}{a_s/Z}=c\frac{a_r}{a_s},
\qquad
\log\frac{a'_r}{a'_s}=\log\frac{a_r}{a_s}+\eta g.
\]

This explains the constant **log-odds** increment. Probability changes are state dependent:

\[
a'_r-a_r
=\frac{a_rc-a_r[1+a_r(c-1)]}{1+a_r(c-1)}
=\frac{a_r(1-a_r)(c-1)}{1+a_r(c-1)}.
\]

For ηg≥0, a_r cannot decrease; its gain becomes small near 0 or 1. At ηg=0 nothing changes.

Starting uniformly and reinforcing only r on n updates with constant g=1 gives unnormalized weights `(exp(nη),1,…,1)`, hence the PDF's page-8 expression:

\[
a_r^{(n)}=\frac{\exp(n\eta)}{\exp(n\eta)+R-1}
=\frac{1}{1+(R-1)\exp(-n\eta)}.
\]

The second form avoids exponentiating a large positive nη. For variable rewards, replace nη by the accumulated sum of η_t g_t. For arbitrary initial affinities, initial weights remain in the numerator/denominator. Updates need not be consecutive in wall-clock time if the learner receives no other affinity updates in between. The formula describes that learner's prescribed update events; it does not establish that competition will supply those events or that every regime gets a specialist.

For a fixed multiset of update events and rewards, multiplying the weights commutes. Changing the stream order in the coupled algorithm can change winners, rewards and learned capabilities, so the entire system is not order invariant.

**Numerical limits.** With R=4 and η=1, the unmodified core reached exact floating-point zeros in nonwinning coordinates at update 745. With η=1000 the helper raised `OverflowError`. The normal-scale closed-form comparison over 100 updates had maximum error 3.33×10⁻¹⁶. Thus the exact-arithmetic claim is valid while the unrestricted implementation claim is false. A future implementation should retain log weights, validate rates and test numerical limits; converting log weights to floating probabilities may still underflow, so internal information must not be discarded. Fixed share is a separate algorithmic change, not merely a numerical fix.

**Fixed share and update clocks.** To avoid overloading the PDF's ρ, use d for evidence retention in M1 and ε for M4 share:

\[
a'=(1-\varepsilon)a^{EG}+\varepsilon u,
\quad u_j=1/R,
\quad 0\le\varepsilon\le1.
\]

The sum is `(1−ε)*1+ε*1=1`; nonnegativity gives a′_j≥ε/R. At ε=0 this is original EG; at ε=1 it is uniform. At η=0 but ε>0 it still moves toward uniform. Repeated no-evidence sharing yields a^(n)−u=(1−ε)^n(a^(0)−u). Applying it every global step therefore erodes dormant identity; applying it only on selected learner updates has different behavior. A floor in regime affinity does not itself ensure any learner receives a training opportunity under deterministic argmax allocation.

**Beta discounting.** With prior (a₀,b₀), the coherent discounted-count recurrence is

\[
a'=a_0+d(a-a_0)+y,\qquad b'=b_0+d(b-b_0)+(1-y),\quad 0\le d\le1.
\]

The PDF sets a₀=b₀=1. For binary y and d=1 this is Beta–Bernoulli conjugate updating. For d<1 it discounts evidence and is not the exact stationary posterior. Fractional y∈[0,1] is a useful pseudo-count heuristic, not automatically a likelihood model for an arbitrary continuous reward. Updating only selected evidence must respect how it was selected. A threshold can discard reward magnitude; if the desired objective really is success probability above a threshold, that threshold is part of the task rather than an error. Compare reward modeling and feedback availability separately.

**M2 coefficient equivalence.** The PDF's score can be rewritten without approximation:

\[
q_{ir}+\lambda_1 a_{ir}-\lambda_2(\max_s a_{is}-a_{ir})
=q_{ir}+(\lambda_1+\lambda_2)a_{ir}-\lambda_2\max_s a_{is}.
\]

Thus “commitment penalty” simultaneously adds more current-affinity weight and subtracts a learner-specific concentration term. If all learners have the same maximum affinity, the latter term is constant across learners and does not change the winner. Compare scores at matched total current-affinity coefficient; otherwise a supposed penalty benefit could simply be stronger affinity reinforcement. Also, subtracting λ/R uniformly never changes the argmax.

**What must replace the overbroad retention argument**

For an LRU store of size K, if r was most recently refreshed at dormancy onset and is never accessed during dormancy, it is evicted after K distinct foreign accesses that update LRU order. Without the most-recent assumption, fewer may suffice. This is a statement about the foreign accesses received by r's holder, not about the name of the routing rule.

For soft interference, let s₀ be retained strength and δ_j∈[0,1) the actual damage fraction on foreign update j. Repeated multiplication gives

\[
s_D=s_0\prod_{j=1}^{D}(1-\delta_j).
\]

For constant δ>0 this becomes s₀(1−δ)^D. More generally it tends to zero if cumulative log damage diverges; a sufficient condition is sum δ_j=∞. In the repository, damage depends on overflow and can cease, so a uniform δ>0 cannot simply be assumed. Useful performance also requires a relationship between stored strength and predictive risk; non-prior counts alone need not mean competence.

The existing argument has three missing implications:

- A reward-driven allocation does **not** imply r's holder receives infinitely many destructive foreign updates. A two-expert competence router can send every active task elsewhere, preserving the dormant expert. This was instantiated in the diagnostic.
- A reward-independent regime map does **not** imply zero foreign updates. Several regimes can share the same assigned learner, particularly when N<R. A fixed covering map can still forget under interference.
- IID regime draws do **not** make arrivals of new distinct regimes IID Bernoulli(p): discovery probability changes as the set already seen grows. A negative-binomial bound requires an explicit hazard condition or a valid stochastic domination argument. The assertion that a deterministic sliding window is always faster than the IID process likewise needs a coupling/proof, not an analogy.

A revised theorem should assume and quantify harmful exposure or protection directly, and then analyze which allocators satisfy those assumptions. Do not claim universal necessity of reward independence. The log-odds limit does not prove the GAUSE allocation freezes, supplies coverage, or prevents foreign updates.

**Component regret, SI and Markov claims**

Hedge bounds compare cumulative weighted expert rewards/losses with a declared comparator on the supplied sequence. Such bounds can accommodate appropriate adaptive sequences; endogeneity alone is not the whole problem. GAUSE's affinities are over regimes, while its decisions allocate learners and its objective is task loss. A proof must connect the two, handle training-dependent learner states and specify what feedback is observed. A component potential argument does not supply that connection.

High affinity SI measures concentration. Four identical single-regime specialists have SI=1 but can cover only one of four required regimes. Actual functional coverage needs held-out predictions, not affinity or assignment counts. For R=1, normalized entropy divides by log(1)=0; report SI as not applicable or declare a convention without using it as a theorem.

The affinity matrix alone is generally not Markov: equal affinities with different method beliefs or neural weights can produce different future winners. A full state can include learner/optimizer state, beliefs, affinities, detector memory, router state and environmental state (plus time/schedule for nonstationarity). Whether that is a useful Markov model depends on an explicit transition model. Calling the full simulator Markov does not imply a finite transition matrix, an invariant distribution or convergence under drift.

**Executed checks and pilot**

`diagnostics/audit_probe.py` completed 11 assertions/checks, including reproduced defects and constructed counterexamples. A successful assertion here means the reported behavior was reproduced, not that GAUSE passed a scientific validity test. The JSON records exact values and source/script hashes.

Three runs of the original core with N=8, R=4, M=4 and 2,000 steps had median loop runtime **0.07149 seconds**. These were synthetic throughput runs, with separate environment and algorithm seeds; reward table generation and import time were outside the measured loop. Extrapolating only this inexpensive core to 32×12×20×3 runs of 10,000 steps gives about **2.29 serial CPU hours**, before probes, more expensive learners, tuning, statistics, I/O and thermal effects. This is a sizing example, not an estimate for the complete proposed study. No neural runtime was measured.

The initial diagnostic attempt completed its checks but failed while querying optional hardware metadata; the script was made tolerant of unavailable metadata and rerun successfully. No experimental result was overwritten.

**Preliminary verification versus later theory**

Complete now: signal definitions, invariants, clocks, limiting cases, implementation identities, feedback timing, budget contracts and elementary counterexamples. These determine whether the experiment is meaningful.

Complete after selecting a defensible architecture: regret against an attainable resource-matched policy class, nonstationary assumptions, joint convergence/stability analysis, rates for false alarms and adaptation, and any population-coverage guarantees. A later theory stage cannot excuse using a known-invalid foundational implication during development.
