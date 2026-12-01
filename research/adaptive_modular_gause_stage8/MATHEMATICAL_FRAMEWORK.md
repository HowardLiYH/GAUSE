# Activation, learning exposure and functional interference

This is an explanatory framework for the existing results, **not a new theorem or algorithm**. The key gap is between “few modules are used for one prediction” and “few old functions can be changed by learning.” A minibatch combines inputs, historical replay can evaluate different routes, and a shared router can influence many functions. All three expand the dependencies that matter.

## Objects and distinctions

At time t, partition the trainable vector into blocks θₘ ∈ Rᴾᵐ, m=1,…,M, plus any router block θᵣ. The current parameter state and past observations form history Hₜ. For an input x, let aₘ(x,t) be one if module m is selected for prediction, zero otherwise. This is a forward-activation indicator, not a claim of useful contribution.

For the training minibatch Bₜ={x₁,…,xₙ}, let uₘ(t) indicate permission to update block m. In G, an expert is eligible if any current example selects it:

$$u_m(t)=\mathbf1\!\left[\sum_{i=1}^n a_m(x_i,t)>0\right].$$

For C, the learning path is selected once for the observed context and permits exactly its two blocks; serving may use another path. Thus one should not silently apply G's per-input union rule to every architecture.

Let dₘ(t) be the final block of the descent direction after any projection and clipping. Write θₘ⁺=θₘ−ηuₘdₘ. A block can be eligible but have dₘ=0. Record permission uₘ, actual change 1[θₘ⁺≠θₘ], norm η‖uₘdₘ‖, and the effect on old functions separately. Router coordinates are an additional dependency block even when two examples select disjoint experts.

## Why sparse inputs can produce dense batch exposure

Define pₘ=P(aₘ(x,t)=1 | Hₜ,c), conditional on the current public context c. If the n inputs are independent and identically distributed conditional on that state/context, then:

$$\begin{aligned}
q_m&=P(u_m=1\mid H_t,c)\\
&=1-P(a_m(x_1,t)=\cdots=a_m(x_n,t)=0\mid H_t,c)\\
&=1-\prod_{i=1}^n P(a_m(x_i,t)=0\mid H_t,c)\\
&=1-(1-p_m)^n.
\end{aligned}$$

The second line uses the complement of “never selected.” The third uses the stated conditional independence; it is not valid for arbitrary correlated batches. No independence between *different experts* is needed. Linearity of expectation gives E[∑ₘuₘ | Hₜ,c]=∑ₘqₘ regardless of expert-to-expert dependence.

For four experts, top-2 selection and a hypothetical balanced router pₘ=1/2, a batch of 16 gives qₘ=1−2⁻¹⁶≈.9999847. This hypothetical value is **not a fit to the experiment**. Actual context-conditioned probabilities can be highly uneven and change over time. Even if conditional independence holds, replacing them with a pooled mean is invalid:

$$E[1-(1-p_m)^n]\ne 1-(1-E[p_m])^n.$$

For n≥2, the second derivative of 1−(1−p)ⁿ is −n(n−1)(1−p)ⁿ⁻²≤0. Jensen's inequality therefore makes the left side no larger than the right. Correlation within a batch introduces another reason not to use the pooled shortcut. The deterministic top-2 union bounds are simply 2≤∑ₘuₘ≤4.

Existing Stage 7B A-GEM traces give mean per-expert batch opportunity .9606912879. Multiplying by four yields 3.8427651515 eligible experts per batch on average. This is an empirical opportunity count, not proof that each expert changed equally or that four complete backward passes occurred per example. [Existing descriptive artifact](../adaptive_modular_gause_stage7b_execution/analysis/report_descriptives.json).

## Exposure overlap is a warning indicator, not a damage score

For an old capability k, define bₖₘ=P(aₘ(x,t)=1 | x∼Dₖ,Hₜ), the fraction of its inputs using module m at the current state. One descriptive exposure measure is

$$O_{k,t}=\sum_m u_m(t)b_{km}.$$

A capacity-weighted version replaces each term by Pₘuₘbₖₘ/∑ⱼPⱼ, where Pₘ is the fixed number of parameters in block m. Lowercase pₘ above remains an activation probability. Shared-router dependence must be recorded separately, rather than hidden in an expert-only overlap measure.

High overlap gives more possible channels for change. It cannot determine the sign: the same update can help an old capability, damage it, or lie in a direction to which it is insensitive. Useful contribution and adequate competence also cannot be inferred from O.

## From permitted changes to old-risk change

Use a separate symbol v for the complete masked descent vector: v=(u₁d₁,…,u_Md_M,dᵣ). For an old risk Lₖ(θ)=E₍ₓ,ᵧ₎∼Dₖ[ℓ(fθ(x),y)], assume the expected loss and gradient exist, differentiation and expectation can be interchanged, route membership is fixed locally and Lₖ is differentiable with L-Lipschitz gradient along the update segment. The first-order expansion is

$$L_k(\theta-\eta v)-L_k(\theta)
=-\eta\langle\nabla L_k(\theta),v\rangle+R,$$

where |R|≤Lη²‖v‖²/2. Splitting the inner product into parameter blocks gives

$$-\eta\sum_m u_m\langle\nabla_m L_k,d_m\rangle
-\eta\langle\nabla_r L_k,d_r\rangle+R.$$

A positive gradient–direction inner product predicts a decrease because the update subtracts ηv. A negative one predicts local harm. Even a nonnegative inner product does not guarantee finite-step improvement: curvature contributes R. The smoothness assumption cannot be asserted globally for hard top-k routing.

A-GEM constrains an **estimated aggregate** replay gradient, ĝᵣₑₚˡᵃʸᵀv≥0. A nonnegative average can contain negative individual terms. Capability GEM instead constrains each sampled ĝₖᵀv≥0, but ĝₖ need not equal the independent distribution gradient ∇Lₖ. Neither condition removes curvature or sampling error. These are standard projection/first-order distinctions, directly relevant to the observed Stage 6A/6B mismatch between sampled repair and retained performance.

## Hard routing requires an extra term

Let Sₜ(x) be the old top-k membership. Define Lₖ(θ;S) as loss using forced membership S but recomputing the selected-set softmax with the supplied θ. Define Lₖᵈʸⁿ(θ) as loss with its normal θ-dependent hard membership. Adding and subtracting one quantity gives the exact identity:

$$\begin{aligned}
L_k^{dyn}(\theta^+)-L_k^{dyn}(\theta)
={}&[L_k(\theta^+;S_t)-L_k(\theta;S_t)]\\
&+[L_k^{dyn}(\theta^+)-L_k(\theta^+;S_t)].
\end{aligned}$$

The first term changes weights and selected probabilities while keeping old membership. The second isolates the additional effect of membership changes at the new parameters. Selected softmax probabilities must remain differentiated in the first term; hard membership itself is not differentiable. Only the first term is eligible for the local smooth-branch calculation above. A fixed-branch gradient constraint does not bound the second term without further assumptions on margins, outputs and route changes.

Existing Stage 7B route-flip and hybrid expert/router diagnostics are descriptive instances of this distinction. They do not constitute a controlled explanation of the long-run G/H gap: those systems have different histories, cold starts and replay exposures.

## Contribution, redundancy and the proposed scientific use

Removing a module and increasing loss establishes a useful contribution under that removal definition. It does not show that the module is individually adequate or represents a named latent component. Two adequate complete paths are not independent backups if they share a trainable block or a router. Actual redundancy requires both functional adequacy and a declared dependence criterion.

The framework suggests a reporting chain: **activation → eligible blocks → actual changes → old-risk alignment → finite-step change → long-run retention**. It does not let one skip the intermediate measurements. Our contribution candidate is an empirically tested account of where this chain fails under a fixed resource contract, not invention of the chain's elementary identities. NTK-overlap theory, parameter isolation, SEED's selective training and modern CL-MoE methods already address closely related mechanisms. [Prior-art limits](PRIOR_ART.md).

**Key takeaway:** sparse prediction controls which computations an example uses; retention depends on which shared parameters learning changes and what those changes do to old functions.
