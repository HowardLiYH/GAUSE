# Stage 3 mathematics

## The intervention

At time t, task r_t is observed and each learner i has parameters theta_i. Current minibatch mean squared loss is ell_i(t), and quality is q_i(t)=1/(1+ell_i(t)/1.01). Affinity alpha_i is the exponential of the inherited log-affinity state. The original score is

`S_i(t) = q_i(t) + 1.5*alpha_(i,r_t)(t) - 1.5*(max_s alpha_(i,s)(t)-alpha_(i,r_t)(t))`.

Gated selection maximizes S over experts with `q_i >= max_j q_j - .05`, using the inherited persistent-identity seeded tie rule. Competence selection maximizes q with the same tie convention. The matching control minimizes its unchanged balanced assignment objective, including switch penalty .03, using updated current-loss EMA values; it is not replaced by independent greedy choices.

Let a_t be the number of previously completed updates in the current observed visit. It resets to zero when a different task is observed. Persistent policies reassess at a_t in {0,10,20,...}; otherwise they keep their last selected persistent identity. Continuous policies reassess every step. Every observed transition therefore triggers a new decision without looking ahead at a visit boundary.

The recipient receives exactly the inherited SGD or A-GEM update. In gated policies, its affinity receives the inherited independent post-update quality-weighted EG update on every step, including held steps. A held assignment does not freeze affinity or quality estimates. The matching ownership map, historical protection map and prediction server retain their distinct roles.

## Why the gate guarantee does not persist automatically

At a reassessment tau the selected i satisfies `max_j q_j(tau)-q_i(tau) <= delta`. Nothing in the selection rule bounds how qualities evolve after tau. For example, qualities (.8,.79) can select expert 0; if the next qualities are (.1,.9), holding expert 0 gives shortfall .8, above delta=.05. Persistence is not a safety guarantee.

A conditional bound requires an additional assumption. Suppose every expert satisfies `|q_j(tau+h)-q_j(tau)| <= b*h`. Then

`max_j q_j(tau+h) <= max_j q_j(tau) + b*h`,

because the same bound holds for every j. Also `q_i(tau+h) >= q_i(tau)-b*h`. Subtracting gives

`max_j q_j(tau+h)-q_i(tau+h) <= max_j q_j(tau)-q_i(tau)+2*b*h <= delta+2*b*h`.

This is a conditional inequality, not an assumption verified in the minibatch benchmark. Changing samples and parameters can make qualities fluctuate. The experiment therefore measures actual shortfall, excess over delta, violation frequency and counterfactual disagreement instead of asserting this bound holds with a favorable b.

## Causal prediction and causal allocation

Prediction serving uses the old task-loss EMA before the current target. Allocation may use the current target after the prediction has been scored. A same-state continuous winner uses that same current feedback and current actual affinity state; it is an observer decision on a held round. It is not the winner of a hypothetical continuous trajectory, whose earlier updates and affinities would generally differ.

The Stage 2 A-GEM halfspace projection, FIFO timing, historical recipient proxy and their limitations are unchanged; see [Stage 2 mathematics](../adaptive_modular_gause/MATHEMATICS.md). This stage adds no gradient constraint or retention responsibility guarantee.

## Paired effects and interaction

Let L_e(p,u,c) be mean pre-update served loss over rounds 100–899 in environment e, averaged over the two fixed initialization seeds. Policy p, update rule u and condition c are experimental factors.

For candidate p versus reference b under the same u,c, the environment-level relative effect is

`R_e = [L_e(p,u,c)-L_e(b,u,c)] / L_e(b,u,c)`.

Average the twelve R_e values; do not divide aggregate losses and call it the same statistic. Initializations and ten-update windows are correlated measurements within environments, not extra independent replications.

For allocation family a (gated or competence), define the absolute persistence×protection interaction

`I_e = [L_e(a_persistent,AGEM)-L_e(a_continuous,AGEM)] - [L_e(a_persistent,SGD)-L_e(a_continuous,SGD)]`.

Negative I means persistence benefits A-GEM more, in absolute MSE. It neither proves that affinity adds value nor that persistent GAUSE beats matching. Those are separate C and D comparisons. A policy intervention can establish an effect of ten-update commitment within this benchmark; conditioning on its realized switch count does not establish the causal effect of a switch in isolation.

## Offline replay geometry

For the Stage 2 replay direction v=(g+m)/2, expand its squared norm:

`||v||^2 = (1/4)(g+m)^T(g+m)`

`= (1/4)||g||^2 + (1/4)||m||^2 + (1/2)g^T m`.

The last equality uses symmetry of the scalar inner product: g^T m=m^T g. Saved gradient norms and dot products suffice to verify this identity without new training. The first term reflects the half-current weight; the other terms involve memory. This is an exact vector-energy decomposition, **not** an additive decomposition of nonlinear finite-step loss or a causal estimate of the weight's effect. A half-step-only control is absent from Stage 2.

## Capability and ownership

The task capability is the minimum of expert task-average probe losses. The historical training recipient may not attain that minimum. An almost equal pair of losses may describe two good experts or two bad experts. The offline analysis reports absolute loss relative to a zero predictor at all prespecified thresholds, plus owner-versus-best agreement and excess loss. None of these finite-probe diagnostics certifies safe responsibility transfer, which remains unimplemented.
