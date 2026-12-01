# Capability-specific protection: mathematical design

The question is whether protecting an average can conceal damage to one of its members. A-GEM constrains one weighted average historical gradient. Individual constraints protect each sampled capability's local loss direction, at a possible cost to current learning. Neither guarantees finite-step population retention.

## Objects and sign convention

Fix one saved state. The selected expert has parameters theta in R^p, p=224. Let g=∇L_current(theta) be its current mean-loss gradient. For k≤4 eligible inactive capabilities, let h_s=∇L_memory,s(theta), computed on that capability's subset of the SAME sampled history. Stack h_s^T as the rows of H in R^(k×p). Let w_s=n_s/Σn_s≥0 be sample-count weights and m=H^T w the concatenated-sample mean gradient. These are fixed vectors at this state, not expectations over future gradients.

A descent update is theta_new=theta−ηv, with η=.03. The first-order historical loss change is −η h_s^T v. Thus h_s^T v≥0 is the local nondamage constraint. A negative inner product predicts increased historical loss; the sign would reverse if we defined the parameter displacement as the optimization variable.

## Primal, dual and KKT, line by line

The proposed mathematical projection is

min_v ½||v−g||², subject to Hv≥0.

Zero satisfies every homogeneous constraint, even with inconsistent/opposed gradient directions. The feasible set is a closed convex polyhedral cone. The strictly convex objective therefore has a unique primal minimizer. Feasibility alone says nothing about useful progress.

Introduce multipliers alpha≥0 for −Hv≤0. The Lagrangian is

L(v,alpha)=½(v−g)^T(v−g)−alpha^T Hv.

Stationarity with respect to v gives v−g−H^T alpha=0, hence v=g+H^T alpha. Substituting this expression, the quadratic term is ½ alpha^T HH^T alpha, while the subtracted constraint term is −alpha^T Hg−alpha^T HH^T alpha. Their sum gives the dual function

q(alpha)=−½ alpha^T HH^T alpha−alpha^T Hg.

Maximizing q is equivalent to minimizing

min_alpha≥0 ½ alpha^T HH^T alpha+(Hg)^T alpha.

The k-variable dual replaces the p-variable primal. KKT conditions are:

- Primal feasibility: Hv≥0.
- Dual feasibility: alpha≥0.
- Stationarity: v−g=H^T alpha.
- Complementarity: alpha_s(h_s^T v)=0 for each s.

For this convex quadratic problem with linear constraints, a point satisfying these conditions is optimal. Polyhedral normal-cone optimality supplies multipliers even when opposing constraints eliminate strict feasibility. Rank deficiency may make multipliers nonunique; it does not remove uniqueness of v.

Multiplying stationarity by v and using complementarity yields ||v||²−g^T v=alpha^T Hv=0. Therefore g^T v=||v||²≥0. The projection cannot produce a first-order current ascent direction in exact arithmetic, but it can produce v=0 and eliminate all current progress. Also ||g−v||²=||g||²−||v||². These identities are numerical verification checks, not a future-learning theorem.

## Relation to aggregate A-GEM

If Hv≥0 and w≥0, then m^T v=w^T Hv≥0. Thus the intersection of individual half-spaces is contained in the aggregate half-space. The inclusion can be strict. If m=0, the aggregate constraint is vacuous even when individual constraints are restrictive.

When m≠0, A-GEM projects to v_A=g if m^T g≥0, otherwise v_A=g−(m^T g/||m||²)m. The individual projection equals v_A **if and only if v_A satisfies every individual constraint**. Sufficiency follows because v_A already minimizes distance over the larger set and now belongs to the smaller set. Necessity follows because an individual feasible minimizer cannot equal an infeasible v_A. Useful sufficient special cases are an already individually feasible g, or all nonzero rows being positive multiples of a common direction with positive aggregate weight. Equality is state-dependent, not implied by having correlated tasks.

Counterexample: g=(−1,2), h_1=(1,0), h_2=(0,1), equal weights. The aggregate dot product is .5>0, so A-GEM leaves g unchanged. Yet h_1^T g=−1 predicts damage to capability 1. Individual projection gives (0,2). If h_2=(−1,0), the aggregate instead vanishes and the individual cone requires v_1=0. Both examples show why average protection need not protect every member.

## Stability versus useful descent

In one dimension, take current gradient g=1 and historical gradients h_1=1, h_2=−1. Constraints require v≥0 and v≤0, so v=0: useful ordinary descent is completely removed. In two dimensions, adding opposing constraints for both coordinates similarly collapses the feasible cone to {0}. A zero direction is valid, not a numerical failure to be repaired by weakening constraints.

For a differentiable historical loss with L_s-Lipschitz gradient, the descent lemma gives

L_s(theta−ηv)−L_s(theta) ≤ −η h_s^T v +(L_s η²/2)||v||².

Even h_s^T v=0 permits a positive curvature term. For example, L_old(theta)=theta² at theta=0 has h=0; every direction passes the first-order constraint, but any nonzero displacement increases old loss. Sampled h_s can also differ from a distribution-level gradient q_s. Decomposing q_s^T v=h_s^T v+(q_s−h_s)^T v shows that sampled compatibility leaves a mismatch term unconstrained. Our independent probe gradients diagnose this term; they are never policy inputs.

## Deterministic active-set calculation

For nonzero rows, positive normalization A_s=h_s/||h_s|| preserves the feasible cone and primal minimizer. Exact-zero rows are tautologies. Near-zero nonzero rows are retained and normalized using a scale-stable norm; their informational uncertainty is reported rather than silently discarded.

Enumerate all 2^k≤16 subsets S of active constraints. With v=g+A_S^T alpha_S and A_S v=0, solve (A_S A_S^T)alpha_S=−A_S g. The implementation uses `lstsq` with relative singular-value cutoff 1e−12 on the Gram matrix, then verifies residuals, nonnegative multipliers, all inequalities and complementarity. Duplicate/rank-deficient constraints are handled by subset enumeration and minimum-norm systems; any accepted solution needs a KKT certificate. A cutoff does not authorize dropping a violated original constraint. If none is certified, stop with a numerical failure; zero is not an automatic “optimal” fallback.

Normalized feasibility tolerance is 1e−10 max(1,||g||); stationarity/complementarity checks are scale-aware. Unnormalized inner products remain in raw output. There is no denominator epsilon, diagonal ridge, dual lower-bound margin, soft constraint or randomized search. Global clipping multiplies v by a nonnegative scalar min(1,10/||v||), preserving homogeneous inequalities, although the clipped vector is generally no longer the nearest feasible point.

## Relationship to the original papers and code

GEM motivates per-task gradient constraints; A-GEM replaces these with one sampled reference. Our proposal changes their task/memory contract: recurring versioned capabilities, selected-expert historical-recipient membership, at most sixteen total replay examples split across capabilities, and the existing seven-example-per-capability storage. It is a **capability-indexed GEM-style adaptation**, not an exact reproduction. [GEM paper](https://arxiv.org/html/1706.08840v6), [A-GEM paper](https://arxiv.org/html/1812.00420v2).

The original GEM paper discusses a backward-transfer bias; the inspected official code's `project2cone2` has default dual margin .5 and adds `eps=1e−3` to its Gram matrix. Our homogeneous projection uses neither modification. The paper's empirical results do not transfer automatically to our sampling or solver. [Official GEM implementation](https://raw.githubusercontent.com/facebookresearch/GradientEpisodicMemory/master/model/gem.py), accessed 30 November 2026.

The diagnostic module calculates vectors only. It has no learner, optimizer state, replay insertion or trajectory-continuation interface. Its existence does not authorize Stage 6B training.
