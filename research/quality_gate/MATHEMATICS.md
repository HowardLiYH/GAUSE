# Structural score exclusion and the quality-gate guarantee

This derivation precedes implementation of the new learning experiment. It concerns the V4-derived score used in the preserved neural studies, not every historical GAUSE implementation.

## Objects and assumptions

There are N ≥ 2 learners and R ≥ 2 niches. For learner i, alpha_i is an R-entry probability vector: nonnegative entries summing to one. On the current niche r, write a_i = alpha_(i,r) and m_i = max_s alpha_(i,s). Affinities and qualities are evaluated at the same pre-update state. Lambda ≥ 0 scales both the bonus and penalty. The measured quality q_i lies in [q_min,q_max], with width W = q_max − q_min.

In the experiment, q_i = L/(L + ell_i), where ell_i is the nonnegative finite current-minibatch MSE and L = 1.01. Thus 0 < q_i ≤ 1. Quality is not a probability of correctness. It uses the current target only to choose who trains, after the causal prediction has already been scored.

The original score is

$$S_i=q_i+\lambda a_i-\lambda(m_i-a_i)
     =q_i+\lambda(2a_i-m_i).$$

The second equality distributes the minus sign; the current-niche affinity appears in both the bonus and the penalty.

## Exact two-learner comparison, including non-saturated affinities

Compare specialist s with competitor u. Define

$$G_{su}=(m_s-m_u)+2(a_u-a_s).$$

Subtracting the two scores gives

$$
S_s-S_u=(q_s-q_u)+\lambda[(2a_s-m_s)-(2a_u-m_u)]
       =(q_s-q_u)-\lambda G_{su}.
$$

Therefore s strictly beats u exactly when q_s − q_u > lambda G_su. Equality is a score tie, resolved by the algorithm's tie rule; it is not a guaranteed win or loss. If G_su is positive, affinity imposes a competence advantage that s must overcome. If G_su is nonpositive, this particular affinity comparison does not disadvantage s.

Since q_s − q_u ≤ W, lambda G_su > W is sufficient to make s strictly lose for every quality pair in the declared closed range. At lambda G_su = W, s can at most tie at the extreme endpoints. With the actual finite-MSE qualities, q_u > 0 and q_s ≤ 1, so q_s − q_u < 1. Consequently **lambda G_su ≥ 1 implies strict exclusion** for this quality transform. This distinction between closed-range endpoints and attainable finite-MSE values matters at equality.

With multiple competitors, s wins only if it passes all pairwise comparisons. A single competitor satisfying the exclusion inequality is sufficient to prevent selection; it need not be the eventual winning competitor.

## Saturated specialist versus uniform unused learner

Suppose the specialist has affinity one on a different niche A and zero on new niche r. Then a_s=0 and m_s=1. For an unused uniform learner, a_u=m_u=1/R. Substitution yields

$$S_s=q_s-\lambda,\qquad S_u=q_u+\lambda/R,$$

and

$$G_{su}=1+1/R,\qquad S_s-S_u=(q_s-q_u)-\lambda(1+1/R).$$

For qualities in the closed interval [0,1], strict exclusion for every quality pair follows when

$$\lambda>\frac{R}{R+1}.$$

At equality, only the formal endpoint pair q_s=1, q_u=0 can tie. Under finite-MSE qualities, zero is unattainable, so **lambda ≥ R/(R+1)** already guarantees strict exclusion. For R=4 the threshold is .8. The inherited lambda 1.5 produces an affinity disadvantage 1.5×1.25=1.875, greater than the entire quality range.

This is structural: within these affinity states, improving the specialist's current prediction cannot make it win the new task. The rule does not ask whether that task is compatible with its acquired representation.

## Approximately saturated and approximately uniform states

If alpha_(s,A) ≥ 1−epsilon, then m_s ≥ 1−epsilon. Because total affinity outside A is at most epsilon, a_s ≤ epsilon for a new r≠A. With an exactly uniform competitor,

$$G_{su}=m_s-2a_s+1/R\ge 1+1/R-3\epsilon.$$

Hence lambda(1+1/R−3 epsilon)>W is a sufficient closed-range exclusion condition; use ≥1 for finite-MSE qualities. This bound is sufficient, not necessary. The exact G expression is tighter for a known state.

If the unused learner is only approximately uniform, with every entry within zeta of 1/R, then a_u≥1/R−zeta and m_u≤1/R+zeta. Therefore

$$2a_u-m_u\ge 1/R-3\zeta,$$

$$G_{su}\ge 1+1/R-3(\epsilon+\zeta).$$

The same sufficient exclusion test applies to this lower bound when it is positive. For a special symmetric non-saturated specialist with alpha_A=1−epsilon and every other affinity epsilon/(R−1), and epsilon≤(R−1)/R so A is a maximum, the exact uniform-competitor gap is

$$G_{su}=1+1/R-\epsilon\frac{R+1}{R-1}.$$

These formulas generalize the failure beyond exact one-hot affinities. They do not claim every specialist is excluded: the actual affinity distribution, lambda and quality difference determine the outcome.

## Separating bonus and penalty

Let Delta q = q_s−q_u. The counterfactual score differences are:

| Score | Specialist minus competitor |
|---|---|
| Competence only: q | Delta q |
| Bonus only: q + lambda a | Delta q − lambda(a_u−a_s) |
| Penalty only: q − lambda(m−a) | Delta q − lambda[(m_s−a_s)−(m_u−a_u)] |
| Original score | Delta q − lambda G_su |

For a saturated specialist and uniform unused learner these become Delta q, Delta q−lambda/R, Delta q−lambda and Delta q−lambda(1+1/R), respectively. Thus penalty-only has a finite-MSE structural-exclusion threshold lambda≥1, whereas bonus-only needs lambda≥R for exclusion regardless of competence. Even below that universal threshold, bonus-only can exclude the specialist whenever its actual quality advantage is smaller than lambda/R.

At R=4, lambda=1.5, the penalty alone exceeds the full quality range. The uniform bonus advantage .375 does not exceed that range, but can exceed the realized competence advantages in saved states. The offline decomposition must therefore distinguish **universal exclusion conditions** from **what happens for a particular observed quality pair**.

## The constrained quality gate

Fix delta≥0 and finite measured qualities. Define q_star=max_j q_j and

$$E_\delta=\{i:q_i\ge q_\star-\delta\}.$$

The proposed allocation solves

$$\max_i S_i\quad\text{subject to}\quad q_i\ge q_\star-\delta.$$

At least one maximizer of q is feasible, so E_delta is nonempty. Whichever score-maximizing feasible learner is selected, including any tie resolution,

$$\boxed{q_{i^*}\ge\max_j q_j-\delta.}$$

This is an immediate, deterministic guarantee about **measured current competence**, assuming exact feasibility checks, finite values and delta≥0. It is not an expectation or generalization guarantee. At delta=0, the winner has maximum measured quality, although affinity may resolve quality ties differently from a competence-only random tie rule. When delta spans the quality range, the gate becomes inactive.

For the experiment's quality transform, if q_star>delta, invert the monotone relation ell=L(1/q−1):

$$\ell_{i^*}\le L\left(\frac{1}{q_\star-\delta}-1\right),$$

$$\ell_{i^*}-\ell_{\min}\le\frac{L\delta}{q_\star(q_\star-\delta)}.$$

The second line subtracts ell_min=L(1/q_star−1) and combines the fractions. Delta=.05 means .05 **quality points**, not a 5% MSE guarantee. If q_star≤delta, the quality floor is nonpositive and supplies no finite universal MSE upper bound.

If measured qualities qhat_i approximate some population-quality targets Q_i uniformly within e, an additional conditional bound is available:

$$Q_{i^*}\ge\widehat q_{i^*}-e
\ge\max_j\widehat q_j-\delta-e
\ge\max_j Q_j-\delta-2e.$$

The first and last steps use the assumed uniform estimation error; the middle uses feasibility. No such error bound is assumed or established for the small minibatches here. In particular, nonlinear transformation of a sampled MSE need not be an unbiased estimate of a transformed population MSE.

## Why this does not guarantee useful learning or retention

The chosen learner can currently predict well while an update damages a different task. For differentiable losses and a small gradient step theta'=theta−h grad L_r(theta), first-order Taylor expansion gives

$$L_s(\theta')-L_s(\theta)\approx-h\,\nabla L_s(\theta)^T\nabla L_r(\theta).$$

A low current L_r does not determine the sign of this cross-task gradient product. It also does not determine learning speed, future task demand, whether another learner should acquire a backup capability, or the future serving decision. The gate can remove a useful protective allocation on changed returns, and minibatch fluctuations can change eligibility. The experiment must therefore measure acquisition and retention jointly, keep serving fixed, and treat the competence guarantee as a limited constraint rather than a population-performance theorem.

The verification script checks algebraic identities, boundary cases and the saved first-B score decomposition. Offline winner changes establish only counterfactual selections at fixed states; they are not evidence of improved complete training trajectories.
