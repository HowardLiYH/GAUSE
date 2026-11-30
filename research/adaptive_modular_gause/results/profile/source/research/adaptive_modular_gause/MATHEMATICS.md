# Mathematics: protected updates and population capability

## Objects and objective

At round t, task r is observed. Expert i has parameters theta_i in R^p (p=224 for each population expert, p=448 for the single shared model). A batch B contains inputs and scalar targets. Its loss is `L_B(theta) = mean_(x,y in B) (f_theta(x)-y)^2`. The current gradient g and historical gradient m are column vectors in R^p at the same pre-update parameters. Gradients are deterministic given parameters and sampled batches; the sampling and data stream are random before observation.

The measured objective is expected causal online squared error, subject to fixed model storage, an allowed memory budget and 900 learning opportunities. Retention endpoints impose additional practical acceptance criteria. These constraints do not imply that all allocators should optimize an arbitrary weighted sum of measured scores. Serving, learning recipient selection and retention obligations are distinct decisions.

## Experience replay

With eligible historical batch H, the training objective for this step is

`J(theta) = (1/2) L_B(theta) + (1/2) L_H(theta)`.

Linearity of differentiation gives `grad J = (1/2) g + (1/2) m`. We form that direction once, clip its global norm, and commit `theta_new = theta - eta * clipped(grad J)`. When H is empty we define J=L_B, so the implementation is exactly the inherited SGD step. A nonempty H with zero gradient still changes the current weight to one half. Replay therefore changes both data usage and current-task weighting; it is not an isolated projection intervention.

## Deriving the A-GEM direction

The intuition is to stay as close as possible to the current learning direction while removing its first-order increase in the sampled historical loss. Under a candidate update `theta_new=theta-eta*v`, the first-order historical change is `-eta*m^T v`. To avoid a positive first-order term, require `m^T v >= 0`.

Solve the convex projection problem

`min_v (1/2)||v-g||^2, subject to m^T v >= 0`.

If `m^T g >= 0`, g is feasible and uniquely minimizes the nonnegative squared distance, hence v=g. If m=0, every direction is feasible, again v=g.

For nonzero m and `m^T g < 0`, write the inequality as `-m^T v <= 0`. The Lagrangian with multiplier a>=0 is

`F(v,a) = (1/2)||v-g||^2 - a*m^T v`.

Stationarity gives `v-g-a*m=0`, so `v=g+a*m`. The active constraint is `m^T v=0`. Substituting yields

`m^T g + a*m^T m = 0`,

and therefore `a = -(m^T g)/(m^T m) > 0`. Substitution gives

`v = g - [(g^T m)/(m^T m)] m`.

This solution satisfies primal feasibility, dual feasibility, stationarity and complementary slackness; strict convexity gives the unique projection. In code, let u=m/||m|| and compute `v=g-(g^T u)u`. Scaling by the largest absolute component before normalization avoids underflow in `m^T m`. This is the same mathematical direction, not a new mechanism. Adding epsilon to the denominator instead would leave a negative residual in an active constraint, which is why this implementation does not do that.

For a conflicting step, `m^T v=0`. Since v is orthogonal to the removed component, the Pythagorean identity gives

`||g||^2 = ||v||^2 + (g^T u)^2`.

Thus `||v|| <= ||g||`, and `g^T v = ||v||^2`. For nonconflicting steps these conclusions hold with v=g. A final positive scalar norm clip preserves `m^T v >= 0`; it does not preserve the original unscaled length. The reported energy ratio uses the preclip v. If g=0, the ratio is undefined and is excluded using an explicit validity flag.

Example: `g=(-1,2)`, `m=(1,0)`. Their dot product is -1. Projection removes the first component and gives `v=(0,2)`. The update can keep moving in the second coordinate without increasing the linearized historical loss in the first coordinate.

## What projection does not prove

If historical loss has L-Lipschitz gradient along the step, the smoothness inequality is

`L_H(theta-eta*v) <= L_H(theta) - eta*m^T v + (L*eta^2/2)||v||^2`.

The projection controls the linear term. The remaining curvature term is nonnegative, so even an exactly tangent projected step can increase finite-step loss. Additionally, m estimates a **sampled aggregate** loss. It is not every old task's gradient and is not the population distribution gradient. Individual tasks can worsen; FIFO sampling and stale labels can distort the relevant constraint. These are reasons to measure independent finite-update changes, not implementation failures of the projection identity.

Replay, A-GEM, GEM and the cited orthogonal methods are established prior art. This study claims no novelty for their equations.

## Causal protection set

Let V_s(t) be the most recent visit to task s whose end has been observed by a transition before the current update. Let H_s(t) be its last min(50,visit length) actual recipient identities. Define h_s(t) as the modal identity in H_s(t), ties resolved by the most recent tied identity. If no completed visit exists, h_s is undefined.

For selected i and current r, `P_i(t) = {s: s != r, h_s(t)=i, stored training examples for s exist}`. No future transition or loss is used. For a monolith, every h_s is the only identity, so all historical inactive tasks are eligible. This proxy does not certify competence. Across allocation policies, different h_s trajectories are an endogenous part of the total system treatment.

## Capability, serving and actual interference

For independent task probe distribution D_s define `E_is = E_(x,y~D_s)[(f_i(x)-y)^2]`. The estimated counterpart averages the **whole probe set for each expert first**. Define population capability `C_s=min_i E_is`. If the causal server selects j_s, its task-average error is `S_s=E_(j_s,s)`. Hence the identity `S_s=C_s+(S_s-C_s)` holds and the serving gap is nonnegative on the same probes.

The alternative `E[min_i sample_loss_i]` chooses an expert after seeing each target. It is a different, privileged quantity, generally no larger than `min_i E[sample_loss_i]`; it is not our capability measure or a deployable prediction policy.

For a fixed diagnostic server, finite-update interference is `Delta S_s=S_s(after)-S_s(before)`. Positive values are damage and negative values are transfer. Also record `Delta C_s` and the selected recipient's own `Delta E_is`. If one expert already dominates a task, changing a worse expert may leave C_s unchanged; a zero population-minimum delta does not establish zero individual learning. Redundancy gaps require absolute error context and uncertainty before any proposed responsibility release.

## Factorial interaction

Let Y_e(a,u) be primary MSE in environment e, already averaged over initializations, for allocator a and update u. Within-allocator protection effect is `D_e(a,u)=Y_e(a,u)-Y_e(a,SGD)`. Its interaction relative to matching is

`I_e(a,u)=D_e(a,u)-D_e(matching,u)`.

Negative I means a benefits more from that update change in absolute MSE. It does not imply `Y_e(a,u)<Y_e(matching,u)`. For example: GAUSE changes .40→.30 (gain .10), matching .20→.15 (gain .05). Interaction is -.05, yet protected matching is still better by .15. Report both quantities.

## Future responsibility transfer — hypothesis only

A possible future formulation assigns binary retention obligations z_is subject to at least one capable, retrievable protector per required task and a fixed total capacity budget. One could minimize update restriction and protection cost over these assignments. However, capability thresholds, uncertainty, changing task relevance, transfer feasibility and causal retrievability must first be defined and tested. Requiring `sum_i z_is >= 1` alone does not prove capability coverage. No dynamic handover optimizer or guarantee is implemented here.
