# Population utility for choosing a learning recipient

## Objects and causal information

At round t, let Theta=(theta_1,...,theta_N) be the population. Each theta_i is a fixed parameter vector conditional on the observed history; here N=2 and theta_i is in R^224, giving 448 learned parameters. The current task r is observed. H_t is the set of previously observed tasks other than r. No hidden family or drift label is available to allocation.

For task s and a nonempty assessment dataset B_s, define each learner's task-averaged loss and population capability:

$$\widehat L_s(\theta_j;B_s)=\frac{1}{|B_s|}\sum_{(z,y)\in B_s}(f_{\theta_j}(z)-y)^2,$$
$$\widehat C_s(\Theta;B_s)=\min_{j=1,...,N}\widehat L_s(\theta_j;B_s).$$

The minimum is outside the average. This chooses one best learner for the task on that dataset; it is not per-example oracle routing and not the causal prediction server. The population minimum can be optimistic and does not guarantee deployable serving accuracy.

The current-task dataset is a fresh independent allocation-assessment batch Q_t. For inactive tasks, B_s is the FIFO memory of previous assessment examples. During a decision these datasets are frozen. The gradient-training batch T_t is disjoint from Q_t and memory entries. Stream observations are random; conditional on all decision inputs, the following candidate comparisons are deterministic apart from the predefined identity-based tie draw.

## Candidate updates and exact empirical utility

Compute g_i=grad_theta_i Lhat_r(theta_i;T_t), then clip its norm at the inherited threshold 10. Denote the clipped vector by gtilde_i. The only change in candidate population Theta^(i) is

$$\theta_i^{(i)}=\theta_i-h\widetilde g_i,\qquad \theta_j^{(i)}=\theta_j\quad(j\ne i),$$

with fixed learning rate h=.1. No projection, replay gradient, optimizer momentum or extra fitting is introduced.

With before/after capability evaluated on the same assessment examples, define

$$\Delta_{is}=\widehat C_s(\Theta^{(i)})-\widehat C_s(\Theta),$$
$$G_i=-\Delta_{ir},\qquad D_i=\sum_{s\in H_t}[\Delta_{is}]_+,\qquad U_i=G_i-D_i,$$

where [x]_+=max(x,0). All terms are in MSE units. Damage coefficient one is fixed before any experiment. Select argmax_i U_i, resolving exact ties with the existing seeded persistent-identity rule. Commit precisely that precomputed candidate parameter vector. Even if max_i U_i<0, the one-update requirement still applies; record this event and choose the largest U. There is no abstention arm.

The gain-only control selects argmax_i G_i while computing the same candidates, assessments and D values. The only difference is whether D influences the choice.

## Individual improvement is not population improvement

For one task, let other=min_(j≠i) Lhat_s(theta_j). Before and after capability are min(Lhat_s(theta_i),other) and min(Lhat_s(theta_i^(i)),other). If learner i improves from loss 1.0 to .8 while another already has loss .2, both minima are .2: individual improvement .2, population gain zero. If the best learner worsens from .2 to .4 while another has .3, population damage is .1 rather than its individual damage .2.

This accounts for redundancy, but has an important failure mode: training a weak or unused learner can have zero one-step population value until it overtakes the incumbent. The rule may starve useful future backups or miss multi-step learning opportunities. No exploration or altered objective is added to solve this in the present study.

## Relation to total capability and ignored transfer

Define the equal-task empirical objective F(Theta)=C_r(Theta)+sum_(s in H_t) C_s(Theta) on the frozen assessment datasets. Let P_i=sum_(s in H_t)[−Delta_is]_+ be inactive-task positive transfer. Since x=[x]_+−[−x]_+,

$$F(\Theta)-F(\Theta^{(i)})=G_i-\sum_{s\in H_t}\Delta_{is}$$
$$=G_i-D_i+P_i=U_i+P_i\ge U_i.$$

Thus U_i is a conservative lower bound on this exact empirical equal-task improvement. If selected U is nonnegative, F cannot increase on these frozen datasets. A negative U does not prove F worsens, because ignored positive transfer may compensate. None of this supplies a population-distribution, future-retention or serving guarantee.

Summing damage makes each inactive task contribute separately. As more tasks become known, total protection can grow even if per-task damage is unchanged; replacing the sum by a mean would change the effective trade-off by the number of inactive tasks. The current study uses the required sum. It also omits rewards for inactive-task positive transfer and uses no task-frequency weights. These are limitations, not modifications to try after seeing outcomes.

## Constrained stochastic-optimization interpretation

A constrained discrete decision could maximize G_i subject to Delta_is≤epsilon_s for every protected task, and i belonging to the finite set of one-recipient updates. Introducing slacks v_s≥Delta_is and v_s≥0, a penalized problem is

$$\max_{i,v}\;G_i-\sum_s v_s\quad\text{s.t.}\quad v_s\ge\Delta_{is},\ v_s\ge0.$$

For a fixed i, maximizing this expression sets v_s=[Delta_is]_+, yielding U_i. This is a soft-constraint/penalty formulation with fixed coefficient one. It is related to Lagrangian relaxation of damage budgets, but the coefficients are not optimized dual variables. We do not establish exact-penalty conditions, feasibility of zero-damage updates, strong duality, or satisfaction of hard retention constraints. Requiring one update may force harm.

The procedure is stochastic because gradients, assessment batches and memories are sampled and adapted over time. It solves the finite empirical candidate comparison at the current round, not the full constrained expected-loss problem.

## Gradient interpretation and estimator limits

For a small step and differentiable learner loss,

$$L_s(\theta_i-h\widetilde g_i)-L_s(\theta_i)\approx-h\nabla L_s(\theta_i)^T\widetilde g_i.$$

Aligned gradients can reduce both losses, opposed gradients can increase the other loss. This Taylor approximation assumes local smoothness and a sufficiently small step. Population minima can switch their best learner and are nonsmooth at ties. The implementation therefore evaluates finite candidate updates directly instead of assuming a gradient cosine is an exact damage measure.

For a conditional error bound, suppose for every candidate and original population all learner task-loss estimates are within epsilon_s of their population-distribution values. The minimum is 1-Lipschitz in the max norm, so |Chat_s−C_s|≤epsilon_s. Subtracting before and after gives |Deltahat_is−Delta_is|≤2epsilon_s. The positive-part map is also 1-Lipschitz; summing gives

$$|\widehat U_i-U_i^{\rm pop}|\le 2\epsilon_r+2\sum_{s\in H_t}\epsilon_s=:E.$$

If ihat maximizes estimated utility and i* maximizes population utility among the same candidate updates,

$$U_{i^*}^{\rm pop}-U_{\hat i}^{\rm pop}
\le(U_{i^*}^{\rm pop}-\widehat U_{i^*})+(\widehat U_{\hat i}-U_{\hat i}^{\rm pop})\le2E,$$

where estimated optimality makes the omitted middle term nonpositive. This is conditional, not a supplied confidence bound. Small FIFO buffers, reuse-dependent parameters, nonlinear minima and selection bias mean these uniform errors are not known here. The current assessment batch is independent of the gradient batch, but adaptive memory reuse does not create independent repeated tests.

Under drift the FIFO represents the latest observed labels, not an oracle current distribution. Old A is not treated as a protected inactive task while A is active. It refreshes naturally as new A assessments arrive, without a drift detector. Diagnostic reference losses on independent finite probes are estimates too. We compare estimated and reference changes, not claim access to exact population truth.
