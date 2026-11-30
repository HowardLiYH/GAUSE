# Architecture alternatives and mathematical questions

**Design analysis only.** Stage 4A did not establish that specialization caused missing redundancy. Allocation, task geometry, model capacity, feedback and protection could all contribute. This document treats excessive specialization as a hypothesis, not a retrospective causal explanation.

## Useful specialization is a performance question

| Concept | Operational meaning | Easy confusion to avoid |
|---|---|---|
| Functional specialization | An expert is relatively competent on a subset of task/version distributions | Affinity concentration alone does not measure that competence |
| Parameter isolation | Different tasks use disjoint or frozen parameter subsets | It can preserve a poor predictor as well as a good one |
| Reusable representation | A computation helps more than one task | It need not be available independently in two experts |
| Independent capability redundancy | At least two independently mutable experts meet a full capability requirement | Two heads using one shared trunk are not independent copies |
| Beneficial sharing | Reuse improves learning/retention/resource performance under matched information | A common latent factor is a possible source of benefit, not observed positive transfer |
| Unnecessary duplication | Extra representation costs exceed its retention, retrieval and future flexibility value | A presently idle backup can have option value |
| Available learning capacity | Directions, parameters, memory and update resources usable without unacceptable damage | Number of assigned tasks or inactive experts is not a sufficient measure |

Do not maximize a specialization index or force redundancy as an end in itself. A useful objective is low served loss and retained capability under fixed resources, with specialization/sharing/backup counts as separate diagnostics. A possible formal objective is

\[
J(\pi)=\mathbb E_\pi\sum_{t=0}^{H}\gamma^t\left[L^{serve}_t+\lambda\sum_{s\in S^{retain}_t}\omega_s(\min_iL_s(\theta_i)-\epsilon_s)_++\kappa C_t\right],
\]

subject to model, storage and compute caps. Here π denotes the full learning/retention policy, γ a fixed discount, ω capability relevance weights specified by the problem, and C real resource consumption. This is a design objective, not a deployable evaluator-driven score: true risks and future demand are generally unknown. It also requires a served-performance guard because the population minimum can hide retrieval failure. The user-specified retained set cannot be changed merely to improve this objective.

## Three mechanisms that should not be combined in a first test

**Passive transfer:** a suitable alternative already exists. Change a protection obligation without changing weights or creating a copy. Require adequate donor/receiver, useful release, acceptable receiver restriction, current version evidence and causal retrieval. The Stage 4A zero-opportunity result remains the relevant prior evidence.

**Active migration:** spend learning work to create an alternative before releasing the donor. Let B_future be expected discounted future improvement in prediction/retention from the resulting freedom; C_now includes sacrificed current-task updates, migration compute, receiver damage and assessment. Migration is worthwhile only if E[B_future−C_now]>0 under credible demand assumptions, while respecting coverage constraints. A one-step population-minimum gain can be zero during every useful early backup-learning step, so it cannot by itself measure this value. Conversely, a hypothetical future task chosen to make migration profitable is not evidence of expected benefit.

If a future migration uses the existing donor as a frozen teacher and receiver as student, their two parameter arrays may fit the model cap. A separate frozen snapshot, extra optimizer states, teacher targets, distillation forwards or a third model are not free. Under one committed update per step, a migration update must replace an ordinary update; “one ordinary plus one migration” changes the resource contract. Retain-while-copying is a different intervention from passive release. No such updates are authorized now.

For squared loss on the same distribution, Minkowski's inequality gives

\[
\sqrt{L_s(\theta_j)}=\|f_j-y\|_2
\le\|f_j-f_i\|_2+\|f_i-y\|_2
=\sqrt{D_s(j,i)}+\sqrt{L_s(\theta_i)}.
\]

Thus a sufficient population condition for receiver adequacy is √Dₛ+√Lₛ(θᵢ)≤√εₛ. Matching a teacher on seven replay points does not establish Dₛ on the full distribution, nor remove the teacher's error. This identifies both the attraction and the verification cost of migration. [Progress & Compress](https://proceedings.mlr.press/v80/schwarz18a/schwarz18a.pdf) is close prior art for separate active learning and protected consolidation; this separation is not new.

**Compositional reuse:** several tasks draw on a common library, for example fᵣ(x)=f_shared(x)+Σⱼaᵣⱼhⱼ(x). Whole-task ownership can be restrictive when computations overlap, but this expression describes a family of architectures, not a new algorithm. Learned modules need not recover the generator's true factors; arbitrary invertible changes of basis can preserve outputs. Unless identifiable interventions/anchors exist, do not equate a hidden unit or module with a verified physical mechanism.

Shared storage is not backup storage. If A=g+h₁ and B=g+h₂ use one trainable g, damaging g can hurt both. A dependency matrix dₛⱼ records whether capability s relies on module j; an obligation on j cannot be released merely because one task moves away while others still depend on it. For functional parameters θ, the capability gradient must include every shared dependency. Shared parameters also make nominally different expert failures correlated.

## Architecture choices under the model cap

All counts below use twelve-dimensional inputs, scalar outputs and float64 parameters. They are paper designs only; an implementation must also count optimizer state, evidence, routing and temporary work.

| Architecture | Illustrative parameter count | Main strength | Main risk / proper comparison |
|---|---:|---|---|
| Two independent width-16 experts | 2×(12×16+16+16)=448 | Separate mutable copies and simple responsibility interpretation | Duplicate representation cost; whole-task constraints may be coarse |
| Monolithic width-32 network | 12×32+32+32=448 | Simple full-capacity reference with context as input | Shared interference; no independent receiver |
| Shared width-24 trunk, five scalar heads | 12×24+24+5×24=432 | Shared features with version-specific readout | A trunk failure affects many heads; head selection uses the same observable IDs supplied to other arms |
| Five width-6 scalar modules, five learned mixture heads | 5×(12×6+6+6)+5×5=445 | Fixed library and explicit recombination within the weight cap | All module users share failures; module/mixture optimization differs from moving whole-expert obligations |
| Protected-module library | Must reuse the same ≤448 weights; masks/bases charged separately | Can isolate important computations more finely | Protection state and evidence can exhaust memory; no automatic identification of true components |

The library adds no free expert expansion. Unused parameter allowance remains unused; matching only total weights does not match operation count or inductive bias. Any comparison of these architectures is a separate architectural study, not an isolated passive-transfer test. Neither the shared-trunk nor library design is recommended for immediate implementation.

## M2: count balance is one assumption, not a capacity law

Let bᵢᵣ∈{0,1} assign workload r to expert i, Σᵢbᵢᵣ=1. A score qᵢᵣ estimates observable competence or learning utility, while a switching term penalizes changing a prior assignment. The historical balanced map maximizes Σᵢᵣbᵢᵣqᵢᵣ minus switching cost subject to Σᵣbᵢᵣ=2. That encodes four equally counted tasks and symmetric expert loads; it does not prove optimal allocation for three related tasks plus a costly fourth.

| Future reference | Mathematical change and assumption | What must be measured |
|---|---|---|
| Balanced matching | Hard two-per-expert assignment; symmetric task-count load proxy | Retain as working reference, disclose its structural prior |
| Unbalanced matching | Remove equal-count constraint; keep identical score and switching cost, allow 0–4 tasks per expert | Can collapse to one expert; compare to monolith and report starvation rather than preventing it secretly |
| Soft load balancing | Penalize unequal observed update/compute load, e.g. λΣᵢ(loadᵢ−mean load)² | Load weights derive from causal demand, not generator group sizes; λ would need separate prespecification |
| Capacity-aware assignment | Constrain/penalize a set cost Cᵢ(Sᵢ), not merely |Sᵢ| | Capacity estimator validity and metadata/diagnostic costs; cannot use oracle module support in deployment |
| Protection-aware learning allocation | Score feasible learning value after protection and anticipated damage | Additional gradients and uncertain multi-step value; Stage 4A warns local relief is not long-term benefit |

A stylized compositional cost is Cᵢ(S)=Σⱼpⱼ·1{some s∈S needs module j}+Iᵢ(S), where pⱼ is storage/compute cost and I accounts for interference. Two tasks sharing one module can have C({A,B}) less than C({A})+C({B}); incompatible demands can add substantial interference. Therefore task costs are not generally additive. True module supports are evaluator-only, so this formula motivates a research problem rather than providing a usable allocator.

Task versions create another distinction: four parent workloads versus five retained capabilities. An allocation can balance current workloads and still overload one expert's old-version protection. No current matching code is changed. Before any claim for passive transfer in the unequal-family setting, unbalanced matching is a necessary future control: otherwise the alleged advantage might merely repair forced two-per-expert placement.

## M3: which constraint is being released?

For θ⁺=θ−ηv, individual capability protection gives gₛᵀv≥0. GEM-style projection solves minᵥ ½||v−g_current||² subject to those inequalities. Removing one inequality expands the same-state feasible intersection, but the constraint may be inactive, so expansion need not improve current descent strictly. A-GEM uses one aggregate memory gradient; deleting membership can rotate its halfspace and reduce descent, as proved in [Stage 4A counterexample F](../adaptive_modular_gause_stage4a/MATHEMATICS.md).

Soft alternatives allow gₛᵀv≥−ξₛ with ξₛ≥0 and penalize Σₛλₛξₛ; they deliberately permit some local damage and need a justified tolerance. Functional sensitivity instead restricts, for example, E_buffer[||Jₛ(x)v||²]≤δₛ². Jₛ includes shared parameters, so protecting a receiver's private head is insufficient when its trunk changes. Gradients, Jacobians, dual variables, covariance factors and solves have computation/workspace costs; no method is free because it uses fewer examples.

Keep five claims distinct: (1) a constraint is removed; (2) the donor's present projected descent improves; (3) population capability remains adequate; (4) the causal server retrieves it; (5) the receiver can still learn. None implies all the others. First-order tests also omit curvature: Lₛ(θ−ηv)−Lₛ(θ)≤−ηgₛᵀv+(βₛη²/2)||v||² under a smoothness assumption. Small noisy replay memories weaken even that local estimate. No new M3 rule is recommended for implementation before version/evidence reliability is examined.

## A sharper scientific question

The potential contribution is not the combination of matching, A-GEM, context tags and modules. A more defensible question is: **under a fixed total memory/update budget, when does the evidence required to establish a retrievable substitute leave enough resources for that substitute to improve learning and retention?** A related active-migration question asks when paying to create such a substitute has positive future value. Both need identifiable capability versions and strong simple controls; neither is established as novel or empirically successful here.
