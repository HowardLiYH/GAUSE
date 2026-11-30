# Retention responsibility: formulation and counterexamples

**Stage 4A mathematical analysis, not a retention guarantee or an implemented algorithm.** The question is whether changing *who must preserve a capability* can free a learner to adapt. Moving a responsibility label does not move knowledge. It is useful only if another suitable copy already exists, remains accessible, and can bear the obligation.

## 1. Four distinct objects

For N experts, expert i has parameters θᵢ in Rᵖⁱ. A capability s specifies a distribution Dₛ and loss requirement εₛ; old and changed versions of a task are different capabilities when both are designated for retention. Define

\[
L_s(\theta_i)=\mathbb E_{(x,y)\sim D_s}\ell(f_i(x;\theta_i),y).
\]

At a fixed checkpoint θ is fixed; data drawn from Dₛ are random. A finite evaluator mean estimates this risk; it is not its exact value. The binary matrix Z in {0,1}ᴺˣˢ records retention obligations. The four responsibilities are:

| Responsibility | Mathematical object | Present implementation |
|---|---|---|
| Prediction | π(i\|x,s,history) | Task-label EMA server |
| Learning | aₜ, the recipient of the next update | Adaptive balanced matching |
| Retention | zᵢₛ, an obligation to preserve s | Historical-recipient protection map |
| Capacity | Available parameters, admissible update directions, memory and compute | Two fixed experts; bounded memory and update budget |

The historical A-GEM baseline protects **inactive tasks in their recorded owner**, not every old task in every expert. Uniform historical protection is a different proposed control. In SGD snapshots, hypothetical projection costs describe an intervention that was not used to produce those states.

## 2. Coverage, redundancy and competence

The proposed contract is

\[
\forall s:\quad \sum_i z_{i,s}\ge1,
\qquad z_{i,s}=1\ \Rightarrow\ L_s(\theta_i)\le\epsilon_s.
\]

Without additional assignment or capacity constraints, such a Z exists exactly when

\[
\forall s:\quad \min_i L_s(\theta_i)\le\epsilon_s.
\]

For the forward implication, coverage supplies an i with zᵢₛ=1, so its risk is within εₛ and the minimum is no larger. Conversely, choose a minimizing adequate expert separately for each s and assign that expert. This converse ceases to be sufficient when experts have obligation limits, shared dependencies, incompatible future demands or retrieval constraints.

Let Aₛ={i:Lₛ(θᵢ)≤εₛ}. Empty Aₛ means **uncovered**. |Aₛ|=1 means unique capability; |Aₛ|≥2 means adequate redundancy. Neither small loss differences nor a concentrated affinity score establishes membership in Aₛ. An alternate can be adequate while materially worse than the incumbent. We therefore separately examine absolute adequacy, relative tolerance Lₛ(θⱼ)≤Lₛ(θᵢ)+δᵢₛ, and their conjunction, with the retrospective δᵢₛ=max(.01,.1Lₛ(θᵢ)). These are operational definitions, not theorem-derived tolerances.

For independent expert parameters, moving Z does not change any current L. With a shared backbone φ, however, Lₛ=Lₛ(φ,θᵢ), so an update to φ can harm a receiver whose private weights are frozen. Protection must include the relevant full gradient in the joint parameter space. A dependency graph connecting capabilities to shared modules makes this coupling explicit; deleting a local expert obligation cannot free a module still required elsewhere.

## 3. First-order learning freedom

Use the gradient-descent convention θ⁺=θ−ηv, with η>0 and direction v in Rᵖ. Write gₛ=∇Lₛ(θ). Taylor expansion gives

\[
L_s(\theta-\eta v)-L_s(\theta)
=-\eta g_s^Tv+O(\eta^2\|v\|^2).
\]

Thus gₛᵀv≥0 prevents a first-order *increase*. For individual linear constraints and responsibility set Sᵢ,

\[
K_i(S_i)=\bigcap_{s\in S_i}\{v:g_s^Tv\ge0\}.
\]

If Sᵢ′⊆Sᵢ, every direction satisfying all old inequalities satisfies the remaining ones. Therefore Kᵢ(Sᵢ)⊆Kᵢ(Sᵢ′). This is a set inclusion at the **same parameters and gradients**; it is not a comparison of future learning trajectories.

For Euclidean projection of current gradient g onto these closed convex cones, the distance to the enlarged feasible set cannot increase. There is also a useful descent identity. Let p=P_Kg. The projection condition is (g−p)ᵀ(v−p)≤0 for all v∈K. Substituting v=0 and v=2p, both feasible for a cone, gives (g−p)ᵀp=0. Hence

\[
g^Tp=\|p\|^2,
\qquad \|g-p\|^2=\|g\|^2-\|p\|^2.
\]

An enlarged cone reduces the left distance, so ||p||² and current first-order descent gᵀp cannot decrease. The gain is strict only when projection distance strictly decreases; redundant or inactive inequalities can be removed with no effect. This result assumes exact Euclidean projection onto homogeneous constraints, unchanged gradients, and no other nonlinear update transformation. The numerical study reports the inherited clipped direction directly rather than assuming this theorem applies to its aggregate A-GEM update.

If Lₛ has βₛ-Lipschitz gradient, the descent lemma instead gives the finite-step bound

\[
L_s(\theta-\eta v)-L_s(\theta)
\le-\eta g_s^Tv+\tfrac12\beta_s\eta^2\|v\|^2.
\]

The quadratic term remains. For L(θ)=θ² at θ=0, the gradient is zero and every v passes the linear test, yet every nonzero step raises loss. Empirical, stale, aggregated gradients add further uncertainty. No population retention guarantee follows from projection alone.

## 4. Explicit counterexamples A–F

**A — Redundant protection can restrict learning unnecessarily.** Expert 2 is an adequate frozen copy of capability s and shares no trainable parameters with expert 1. At expert 1, let old gradient m=(1,0) and new-task gradient g=(−1,1). Protecting s requires v₁≥0, giving projected v=(0,1) and current descent gᵀv=1. Releasing that obligation permits v=g, giving gᵀv=2. Expert 2's unchanged adequate parameters preserve population coverage in this constructed example. Continued future adaptation or retrieval would require additional conditions.

**B — Similar errors need not mean useful redundancy.** With ε=.5, losses (.80,.81) are nearly identical but neither expert is adequate. Losses (.10,.40) differ much more, yet both are adequate. Relative quality is an additional decision: a .40 substitute may fail an incumbent-relative tolerance despite passing the absolute requirement.

**C — Noisy verification can lose the last copy.** Incumbent risk is .1 and receiver risk .8, with ε=.5. Suppose receiver squared loss is 0 with probability .9 and 8 with probability .1; its expected loss is .8. Even an independent 16-example assessment misses every failure with probability .9¹⁶≈.185. A zero observed loss can falsely justify release; subsequent incumbent risk .9 then leaves population minimum .8>ε. Adaptive buffer reuse does not make this probability an applicable confidence calculation for our actual system; the example demonstrates a failure even under a simpler independent sampling model.

**D — Retained capability can become inaccessible.** Before transfer, both experts have loss .1 and the EMA server favors expert 1. Expert 2 assumes protection; expert 1 later adapts and its old-task loss becomes .9. Population minimum remains .1, but a stale server that still selects expert 1 incurs .9. If router probabilities are task-constant, served risk is ΣᵢπᵢLₛ(θᵢ). For input-dependent routing, the correct expression is E[Σᵢπ(i\|x)ℓᵢ(x,y)]; replacing it by probabilities times unconditional risks is generally invalid.

**E — The receiver can inherit a bottleneck.** A donor may benefit as in A. If the receiving expert's next learning gradient is (−1,0) and its new protection gradient is (1,0), projection becomes zero. Full current first-order learning progress is lost there. Summing normalized donor relief and receiver cost is not a population-value theorem: tasks, gradient scales and future update frequencies differ. Receiving-expert freedom must be monitored separately.

**F — Constraint removal expands an individual-constraint cone, but not necessarily A-GEM's halfspace.** Section 3 proves the former. For the latter take old gradients a=(1,0), b=(0,1). A-GEM's mean reference has normal (1,1)/2, so feasibility is v₁+v₂≥0. Remove a: the new halfspace is v₂≥0. Direction (1,−.5) belongs only to the old set; (−1,.5) belongs only to the new set. The sets are not nested. In particular, current g=(1,−1) is unchanged by the old aggregate (dot product zero), giving descent 2. The new projection is (1,0), giving descent 1. Removing an obligation has **reduced** current learning freedom in this directional sense. Removing the last nonzero aggregate constraint does restore the whole space, and removing a positive multiple of an unchanged normal leaves the halfspace identical. Other special geometries require explicit proof.

The standard nonzero-memory A-GEM direction is

\[
v=\begin{cases}g,&g^Tm\ge0,\\g-\dfrac{g^Tm}{m^Tm}m,&g^Tm<0.\end{cases}
\]

The inherited numerical implementation also handles tiny memory norms and norm clipping. Altering membership can change both the average normal and the sampled examples. The offline analysis reports inherited sampling and a full-buffer task-mean sensitivity separately. [A-GEM primary source](https://arxiv.org/abs/1812.00420); [GEM primary source](https://proceedings.neurips.cc/paper_files/paper/2017/file/f87522788a2be2d171666752f97ddebb-Paper.pdf).

## 5. Task versions, retrieval and statistical limits

An old capability is not obsolete merely because its task changes. If old and new A have the same observable inputs/task label but conflicting targets f₀(x),f₁(x), a version-blind deterministic server cannot always retrieve the desired version. Pointwise,

\[
\tfrac12[(h-f_0)^2+(h-f_1)^2]
=(h-\tfrac{f_0+f_1}{2})^2+\tfrac14(f_0-f_1)^2.
\]

The second term lower-bounds equal-weight average error for a single version-blind output. Better responsibility bookkeeping cannot remove this information limitation. In the saved benchmark, FIFO and EMA are keyed by four labels rather than five evaluator-defined capabilities; after two changed-A batches, a 32-example A FIFO has no old-A samples. Labeling the refreshed memory “old A protection” would be incorrect.

For a *fixed* model, independent samples and bounded loss in [0,B], Hoeffding would give U=mean loss+B√(log(1/δ)/(2n)) as a one-query upper bound. Squared error here is unbounded, models depend on overlapping history, and the same buffer is inspected repeatedly. Those assumptions are not established. Clipping changes the estimand; counting repeated queries as fresh samples is invalid. Our margins and schedules are empirical safeguards, not certificates.

## 6. Resource-constrained responsibility and possible migration

Coverage is necessary, but the design must also satisfy fixed parameter count, total stored-example bytes, metadata bytes and per-step assessment/gradient work. A tiny Z does not make verification or projection free. An atomic ownership transition can prevent an intentional coverage gap in the *record*, but only continued competence and retrieval can preserve useful performance.

If |Aₛ|=1, passive transfer is unavailable. Actively training a receiver may increase its value without changing minᵢLₛ until it becomes adequate. A longer-horizon objective could compare the discounted future learning/retention benefit to migration computation, memory and interference costs. That motivates a separate question, not an authorized intervention here. Consolidation and dual-memory methods already address related role separation; see [literature assessment](LITERATURE.md). No copying, distillation, additional update or migration experiment was performed.
