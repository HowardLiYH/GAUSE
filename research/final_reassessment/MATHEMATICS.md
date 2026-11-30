# Mathematical reassessment of learning allocation

The conceptual gap is between **being useful now**, **improving the population after one update**, and **being worth training for future use**. These are different quantities. A rule can measure the second accurately and still make poor decisions about the third.

The derivations below concern the exact tested objective. Mathematical counterexamples establish limits of general claims; saved-data observations describe this benchmark. Neither by itself identifies a unique cause of the matching advantage. Numerical checks and descriptive calculations are in [offline_analysis.py](offline_analysis.py) and [results](results/analytic_checks.json). They introduce no new training experiment.

## Objects and objective

There are N learners and R tasks; in the final experiment N=2 and R=4. Learner i has parameter vector θᵢ. For one fixed assessment distribution or dataset, let Lᵢₛ be its mean squared prediction loss on task s. The matrix L has shape N×R. These are task-averaged losses, not individual-example losses.

Define the population's best available capability on s by

$$
C_s(\Theta)=\min_{j=1,\ldots,N}L_{js}(\theta_j).
$$

The actual causal server may choose another learner. Thus C measures offline capability, while served loss measures the system's actual predictions. With empirical losses, C is also a minimum of finite-sample estimates; it is not automatically an unbiased estimate of the minimum expected loss.

At a round with active task r, action i applies the fixed SGD update to θᵢ and leaves all other learners unchanged. Write Θ⁽ⁱ⁾ for that candidate population and

$$
\Delta_{is}=C_s(\Theta^{(i)})-C_s(\Theta).
$$

Positive Δ means damage; negative Δ means improvement. Let S be the previously observed inactive tasks. The tested quantities are

$$
G_i=-\Delta_{ir},\qquad
D_i=\sum_{s\in S}[\Delta_{is}]_+,\qquad
U_i=G_i-D_i,\quad [x]_+=\max(x,0).
$$

The selected recipient maximizes Uᵢ, using the locked identity-based tie rule. G can itself be negative. The objective neither rewards positive inactive-task transfer nor permits skipping a required update. The final privileged experiment changed only the datasets estimating L, not these definitions.

## Why an improving learner can receive zero population gain

Fix recipient i and current task r. All other learners are unchanged, so define their best loss as the fixed number

$$
b_i=\min_{j\ne i}L_{jr}.
$$

Before and after training i,

$$
C_r=\min(L_{ir},b_i),\qquad
C_r^{(i)}=\min(L'_{ir},b_i).
$$

Consequently,

$$
G_i=\min(L_{ir},b_i)-\min(L'_{ir},b_i).
$$

Suppose i improves, but both its old and new losses remain above bᵢ. Both minima equal bᵢ, giving **Gᵢ=bᵢ−bᵢ=0**. The learner has improved; the best immediately available predictor has not. Away from ties, C is locally flat with respect to a nonwinning learner's loss.

For example, a specialist has loss 1 and a learner under development improves from 2 to 1.2. Population loss remains min(1,1.2)=1. That zero is correct for immediate capability. The limitation arises if the developing learner could later surpass the specialist and the decision rule never pays the initial training cost.

In privileged saved trajectories, about 40–46% of candidate assessments have exactly zero G while the candidate's own current-task loss decreases by more than 10⁻⁸. The denominator is **candidate assessments**, not selected updates. This establishes frequent use of the flat part of the objective. It does not establish that those learners would have become useful after sustained investment; that counterfactual was not trained.

## An explicit investment counterexample with exact gradients

A small quadratic construction shows why perfect one-step assessment does not ensure a good long-horizon policy. It uses one task, two scalar learners, no inactive tasks and hence D=0. There is no estimation noise.

Let learner i predict fᵢ=aᵢθᵢ for target zero, with loss

$$
L_i(\theta_i)=(a_i\theta_i)^2.
$$

The constants aᵢ set the curvature; θᵢ is trainable. With the same learning rate η=.1 for both learners,

$$
\frac{\partial L_i}{\partial\theta_i}=2a_i^2\theta_i,
\qquad
\theta_i'=\theta_i-\eta\,2a_i^2\theta_i
=(1-2\eta a_i^2)\theta_i.
$$

Substituting into the loss gives

$$
L_i'=(a_i\theta_i')^2
=(1-2\eta a_i^2)^2(a_i\theta_i)^2
=q_iL_i.
$$

Choose

$$
a_E^2=\frac{1-\sqrt{.9}}{2\eta},\qquad
a_N^2=\frac{1-\sqrt{.6}}{2\eta},
$$

so q_E=.9 and q_N=.6. Choose initial θ values to give established-learner loss L_E=1 and new-learner loss L_N=2. Both candidates use one scalar gradient and one committed update.

The first update of E reduces population loss from 1 to .9, gaining .1. The first update of N reduces its own loss to 1.2, leaving population loss at 1 and gaining zero. Greedy G therefore trains E. If N remains untrained, its candidate loss stays 1.2 while E's loss is already at most 1. The same argument applies repeatedly: greedy G keeps selecting E.

Yet two successive updates to N produce 2×.6²=.72, better than E's 1×.9²=.81 after two updates. The difference also appears in cumulative pre-update capability loss, rather than only a favorable terminal snapshot:

| Number of completed updates k | Greedy trains E, best loss .9ᵏ | Invest in N, best loss min(1,2×.6ᵏ) |
|---:|---:|---:|
| 0 | 1 | 1 |
| 1 | .9 | 1 |
| 2 | .81 | .72 |
| 3 | .729 | .432 |
| 4 | .6561 | .2592 |

Over four prediction rounds, use rows k=0,1,2,3 because predictions precede updates:

$$
J_{\rm greedy}=1+.9+.81+.729=3.439,
$$

$$
J_{\rm invest}=1+1+.72+.432=3.152.
$$

Investment initially sacrifices immediate gain, then more than recovers it within the same four-update budget. The terminal values after all four updates are .6561 and .2592.

![Analytic investment example](figures/investment_counterexample.png)

This is an existence counterexample to universal optimality of greedy population gain, even with exact gradients and exact losses. Its learners have different quadratic curvatures and it evaluates best capability, not the experiment's EMA server. It does **not** prove that a particular weaker neural learner in the GAUSE runs deserved investment, or that a proposed exploratory algorithm would find it cheaply. “Always train the weaker learner” would be equally unjustified: if its learning curve cannot cross the incumbent within the relevant horizon, investment can waste the budget.

## Positive transfer and the objective actually optimized

Let positive inactive-task transfer be

$$
P_i=\sum_{s\in S}[-\Delta_{is}]_+.
$$

For any scalar x, x=[x]₊−[−x]₊. Applying this identity separately to each inactive task gives

$$
\sum_{s\in S}\Delta_{is}=D_i-P_i.
$$

Now define the unweighted sum of observed-task capability losses,

$$
F(\Theta)=C_r(\Theta)+\sum_{s\in S}C_s(\Theta).
$$

Subtract the after-update value from the before-update value:

$$
F(\Theta)-F(\Theta^{(i)})
=-\Delta_{ir}-\sum_{s\in S}\Delta_{is}
=G_i-D_i+P_i=U_i+P_i.
$$

Therefore maximizing U need not maximize even immediate reduction of F. It deliberately omits credit for transfer. This is a conservative design choice, not an implementation error.

For a concrete three-task example, take before losses (1,1,1). Candidate A gives (.90,1.05,1); candidate B gives (.92,1.08,.80). A has G=.10, D=.05, P=0 and U=.05. B has G=.08, D=.08, P=.20 and U=0. U chooses A, while total capability-loss reduction is .05 for A and .20 for B. All losses are nonnegative; such before/after population losses can be realized with one active learner and an unchanged worse learner.

On the independent probes of privileged trajectories, the U winner differs from the U+P winner on 2.94% of acquisition decisions, 1.20% of unchanged returns, 13.89% of B/C/D returns after drift, and 6.08% of changed-A decisions. The associated average one-step shortfalls in F reduction are .00110, .00050, .01453 and .00627. These are **same-state analytical alternatives**, not trajectories of a new U+P policy. Adding P could alter future states and other trade-offs; its long-run value remains untested.

## Summed damage changes the meaning of the trade-off

Although the coefficient of D is fixed at one, the number and definition of inactive tasks affect its scale. Suppose candidate A gains .12 on the current task and damages each of m old tasks by .02. Candidate B gains .02 and damages none. Then

$$
U_A=.12-.02m,\qquad U_B=.02.
$$

Subtracting gives U_A−U_B=.10−.02m. A wins for m<5, ties at m=5, and loses for m>5. This does not indicate a numerical bug: protecting more distinct tasks can reasonably require more caution. But splitting one task into several equivalent labels would also increase its total weight, even if deployment demand were unchanged.

The tested sum encodes one unit of importance per task label. It does not encode task frequency, deployment risk or future recurrence probabilities. Averaging damage instead would encode a different objective, not simply repair a faulty estimator. In the four-task experiment at most three inactive tasks contribute, and their identities/number change over acquisition; observed cross-phase differences cannot identify task-count effects independently of changing learners and tasks. No damage-normalization sweep was run.

## Mandatory updates with negative utilities

If both candidates have negative U, maximizing U chooses the less negative candidate and still commits it. For example,

$$
(G_1,D_1)=(.02,.05),\quad (G_2,D_2)=(.01,.02)
$$

give U₁=−.03 and U₂=−.01. If P=0 for both, action 2 increases F by .01. A no-update action would leave F unchanged, but it is outside the fixed experimental action set.

Two distinctions matter. First, U<0 does not imply an increase in F when omitted transfer P is large; the true identity is F reduction = U+P. Second, a locally harmful update can still be useful for future adaptation. Neither negative U nor positive U alone settles its long-horizon value.

Both privileged estimates are negative on 40.03% of acquisition decisions, 61.55% of unchanged returns, 59.81% of B/C/D returns after drift and 57.67% of changed-A decisions. Among those negative-estimate decisions, roughly 65–67% increase independently measured F locally. The remainder illustrate why negative estimated U must not be equated mechanically with actual total damage. Reference probes are finite and the conditioning is on estimates. A no-update policy was not run, and allowing one would change the required-update contract.

## Immediate utility and long-horizon control

The deployment objective is typically cumulative **served** prediction error, potentially with memory, computation and task-specific protection constraints. U instead measures an immediate proxy based on best task capabilities. Even an exact U leaves out future task demand, learning curves, future interference, serving-state changes and the option value of developing another learner.

A suitable state xₜ would include learner and optimizer states, serving EMA, assessment memory, allocation history, available budget, and enough information about task dynamics to predict future observations. When environmental dynamics are unknown, a belief or sufficient history is needed; affinities alone are not a Markov state.

To make the timing explicit, let ξₜ contain the current task, inputs and feedback; let the serving rule be fixed and causal; and let F(xₜ,ξₜ,i) be the next state after feedback and recipient action i. For a finite horizon, a conceptual Bellman equation is

$$
V_t(x)=\mathbb E_{\xi_t\mid x}\left[
\ell_t(\text{causal server},\xi_t)
+\min_{i\in\mathcal A_B(x,\xi_t)}
\left\{\kappa\,c_i(x,\xi_t)
+V_{t+1}\big(F(x,\xi_t,i)\big)\right\}
\right],\qquad V_{T+1}=0.
$$

Here 𝒜_B contains feasible training actions under the budget, cᵢ is their additional cost and κ converts that cost to objective units if a penalized formulation is chosen. The current served loss is already incurred before training selection; the allocation acts through future states. The minimum lies inside the expectation because the recipient is selected after current feedback. If training itself has additional randomness, the candidate continuation value also takes its conditional expectation. Hard resource constraints can replace the optional cost penalty.

This is a problem formulation, not an implemented planner, solved theorem or novelty claim. Stochastic control and value-of-computation work already supply this perspective. The hard question is what simplified state and dynamics permit useful, estimable guarantees under realistic information and computation budgets.

An initially weaker learner merits investment when its **expected future population benefit exceeds the opportunity cost of the updates needed to develop it**, including any damage to other tasks. That depends on the horizon and recurrence distribution. Without restrictions on those futures, the same observed history can precede environments requiring different investments, so current competence alone cannot select a universally best action.

## Assignment stability and learning continuity

The observed switching difference is large, but the exact definition matters. A per-task recipient switch compares its current recipient with its previous recipient, even if other tasks occurred in between. A within-block flip compares adjacent updates on the same currently active task. Switching from the learner used for A to the one used for B at a task boundary is not itself a per-task switch.

| Phase | Matching within-block flips | Practical G−D flips | Privileged G−D flips | Privileged changes at reactivation |
|---|---:|---:|---:|---:|
| Acquisition, 300 rounds | .50 | 45.92 | 29.58 | 0 |
| Unchanged returns, 500 rounds | 0 | 14.75 | 8.75 | .50 |
| B/C/D after drift, 300 rounds | 0 | 27.58 | 18.92 | .75 |
| Changed A, 200 rounds | 0 | 36.92 | 24.83 | .92 |

These are means over 12 runs per condition. Acquisition is identical across return conditions and is counted once in the interpretation. On acquisition, the average share of a block assigned to its dominant learner is 99.69% matching, 89.39% practical and 93.53% privileged. On changed A it is 100%, 87.13% and 91.13%. The privileged method's larger/fresher samples improve continuity, while leaving a sizeable difference from matching.

![Switching and learning continuity](figures/switching_and_continuity.png)

Update history can matter mathematically. For scalar quadratic losses L_A(θ)=½(θ−a)² and L_B(θ)=½(θ−b)², a step of size h gives

$$
T_A(\theta)=(1-h)\theta+ha,\qquad
T_B(\theta)=(1-h)\theta+hb.
$$

Applying A then B gives (1−h)²θ+h(1−h)a+hb. Reversing the order gives (1−h)²θ+h(1−h)b+ha. Their difference is

$$
T_B(T_A(\theta))-T_A(T_B(\theta))
=h^2(b-a).
$$

Thus parameter updates on different tasks need not commute. Allocation changes which updates a learner receives and their order, so learning continuity can matter. This example does not show that fewer recipient switches always improve performance: when a=b the order difference vanishes, and stable assignment to the wrong learner can be consistently poor. Even for one task, splitting updates can be beneficial if another learner has the better future learning curve.

Six-environment descriptive correlations reinforce that caution. Additional privileged versus matching within-block flips correlate with relative MSE harm at Spearman .943 in acquisition and .886 on changed A, but −.029 on unchanged returns and −.319 on B/C/D after drift. These are small, dependent, exploratory comparisons, not causal estimates or selected significance tests. The full [association table](results/switching_associations.csv) includes practical and privileged comparisons. Hard environments may produce both switching and error; wrong grouping or model-state changes may explain both; switching can be a response to difficulty.

The earlier assignment study also found no reliable general benefit from continued V4 adaptation after discovery, but freezing was not uniformly beneficial. It froze an affinity mechanism in a different protocol, not this utility allocator. Existing evidence therefore supports **continuity as a plausible mediator**, while leaving its causal contribution unresolved. No switching-penalty trial is warranted automatically from these observations.

## Matching supplies a structural prior

The matching baseline enumerates balanced assignments of four task labels to two learners: each receives two tasks. It minimizes estimated compatibility cost plus the locked .03 map-change cost. Exact implementation details remain in the [neural core](../neural_pilot/core.py) and [interference protocol](../interference_allocation/PROTOCOL.md). Ordinary matching uses causal loss EMAs; memory matching refreshes losses using the same practical assessment-memory allowance.

This restricts the policy to six labeled balanced maps and imposes a preference for continuity unless estimated compatibility improvement justifies changing the map. The benchmark contains two latent pairs of related tasks, so its structure makes balanced grouping a useful prior. Matching is not given the true family labels, and earlier neural/quality-gate tests show that it does not always discover the correct grouping. In the final six environments it does so in all 12 acquisition runs.

The benefit is broader than “matching has better estimates”: it combines restricted joint assignments, persistent ownership, EMA smoothing and an explicit map-change cost. The privileged policy has better information but none of those structural restrictions. The experiment does not isolate which matching component supplies the largest benefit.

Balanced task counts need not match a future application's needs. A simple counterexample has three A-type tasks, one B-type task, and two genuinely type-specific learners. A 3/1 assignment fits all four; forcing 2/2 assigns at least one A task to the wrong type. This construction demonstrates a limitation of the balance constraint, not a measured success of any GAUSE rule. Unequal task frequencies, heterogeneous model costs or changing task relationships can similarly make task-count balance a poor resource prior.

An independent application requirement should establish such a mismatch before choosing benchmarks. Deliberately weakening matching until a candidate wins would not establish a useful contribution.

## What the mathematics supports

The tested rule has identifiable blind spots: immediate population minima can hide useful development, omitted transfer makes U differ from total capability improvement, task-count sums impose implicit weights, and mandatory updates can accept locally harmful actions. Exact assessment would not remove these properties. The privileged rollout shows that a substantial information improvement also fails to meet the benchmark's prediction/retention criterion.

The missing result is a causal decomposition of the observed matching gap, or a resource-feasible policy with justified long-horizon benefits. The present analysis supports closing the current development sequence and formulating any future investment problem separately, with explicit assumptions and a prior-art comparison before new experiments.
