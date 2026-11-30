# Absolute competence, comparative competence and decisions

The central distinction is that estimating **how good an expert is** and deciding **which expert is better** require different information. An estimator can be wrong about both experts' loss levels while getting their difference right. That can help a comparison without establishing that either expert is adequate.

## Six separate objectives

| Objective | Quantity | What it cannot establish by itself |
|---|---|---|
| Absolute estimation | Lhat_i,s versus current reference risk R_i,s | Correct ordering, adequacy certification or policy benefit |
| Relative ranking | Δhat_s versus Δ_s=R_0,s−R_1,s | Either expert meets an absolute requirement |
| Prediction selection | R_selected,s−min_i R_i,s | Better training allocation or long-run retention |
| Balanced ownership | Current four-parent cost with fixed capacity constraint and switching penalty | Optimal future learning, forgetting or capacity usage |
| Absolute retention adequacy | R_i,s≤ε_s for a specified old version | Independent, fresh evidence that the statement is reliable |
| Safe responsibility transfer | Adequacy plus freshness, retrieval, donor/receiver consequences and independent verification | Established merely by good ranking or a small same-state matching regret |

Stage 5A.1 tests the first four offline. It does not revise Stage 5A's thresholds or failed adequacy decision, and does not test responsibility transfer.

## Why a difference can be useful when absolute levels are wrong

Let R0,R1 be the current independent evaluator mean losses and Lhat0,Lhat1 be causal estimates. For example, R=(1,2) and Lhat=(4,5): each loss is overestimated by 3, but both differences equal −1. Expert 0 is correctly preferred even though an absolute threshold .5 would declare neither adequate.

Conversely, R=(1,1.01) and Lhat=(1.01,1) have small absolute errors but reverse the ranking. The resulting wrong-selection cost is only .01. This is why ranking accuracy should be reported with the reference gap, not alone.

Define Δ=R0−R1 and Δhat=Lhat0−Lhat1. When there is no true tie, choosing the wrong expert incurs exactly

selection regret = |Δ| × 1[wrong expert selected].

If Δ<0, expert 0 minimizes reference loss; choosing expert 1 costs R1−R0=−Δ=|Δ|. The Δ>0 case is symmetric. A true tie costs zero. Thus a tiny ranking error and a large-gap mistake should not be given the same practical weight.

## Paired uncertainty, without a confidence claim

Both experts are evaluated on the same stored n=8 observations. Let ℓ0j and ℓ1j be their squared errors on observation j, with means Lbar0 and Lbar1. Set a_j=ℓ0j−Lbar0 and b_j=ℓ1j−Lbar1. The centered loss difference is a_j−b_j. Its sample variance is

v_d = (1/(n−1)) Σ(a_j−b_j)²

= (1/(n−1)) Σ(a_j²+b_j²−2a_j b_j)

= v0+v1−2c01,

where c01=(1/(n−1))Σa_j b_j is the sample covariance. These are algebraic sample identities; no independence assumption was used. For a descriptive standard error of the sample mean difference, use sqrt(v_d/n). Treating the two sample means as independent instead would give sqrt((v0+v1)/n), dropping the covariance term.

If covariance is positive, pairing reduces this variance relative to the independence approximation. If covariance is negative, pairing increases it. Neither is guaranteed. No normality, population coverage or fresh-sample guarantee follows from this algebra. The examples are small, stored and repeatedly assessed; squared errors are unbounded. We measure empirical interval inclusion against finite-probe reference losses and label it descriptive.

The reference probes likewise evaluate both experts on shared original examples, so their difference SE is computed with the same paired identity. A near-tie flag |Δ|≤2SE_reference describes an uncertain finite-probe ordering, not proof that the true experts are equal.

## Why full ownership needs gap magnitudes

There are four parents r and a saved latest-version pointer p(r). Let S_m be the two parents assigned to expert 0 by balanced map m; the other two go to expert 1. With switch penalty P(m)=.1 times the fraction of owners changed from the saved incumbent,

J(m) = ¼Σ_r R_1,p(r) + ¼Σ_{r∈S_m} Δ_p(r) + P(m).

This follows by replacing R_0,s with R_1,s+Δ_s for each parent assigned to expert 0. The first sum is the same for every map. Therefore, for this fixed same-state objective, **relative differences and switching costs determine the optimizer**; absolute common loss offsets do not.

Knowing only which expert wins each parent is not enough. If expert 0 is better on three parents but can own only two, the size of each advantage determines which two are preferable. A good server ranking need not produce the best balanced map.

A useful elementary error bound makes the distinction precise. Write e_r=Δhat_p(r)−Δ_p(r). Suppose m_hat minimizes the estimated six-map objective and m_star minimizes its reference counterpart, both with the same incumbent/switch cost. Optimality gives Jhat(m_hat)≤Jhat(m_star). Substituting the gap form and cancelling the common baseline yields

J(m_hat)−J(m_star) ≤ ¼[Σ_{r∈S_star} e_r−Σ_{r∈S_hat} e_r]

≤ ¼Σ_{r∈S_star △ S_hat}|e_r| ≤ ¼Σ_r |e_r|.

The middle step uses the triangle inequality after common assigned parents cancel. This is a bound on the **saved-state reference objective**, not a guarantee about population risk or future learning. It helps explain why gap-estimation error is a relevant diagnostic even when absolute adequacy is unresolved. The offline verifier checks this bound numerically with rounding tolerance.

## Time, versions and freshness

A post-update discovery estimate describes the stored post-update weights. The just-updated EMA summarizes pre-update scoring losses and earlier observations. Comparing them on current saved parameters is legitimate; pretending discovery was known before the earlier update is not. Historical allocation reconstruction therefore uses only historical EMA and the incoming map. Hybrid map comparisons use the saved outgoing map as incumbent for a prospective next decision, without future targets or context.

Elapsed stream age and model-update age differ. Ten rounds may update only one expert, leaving the other's parameters unchanged. Conversely, old observations can remain representative if they belong to the same fixed target version. A0 is a separate stationary capability from A1; it is not relabeled when A1 appears. Version-invalid evidence is excluded by the data contract, so age correlations here cannot estimate the cost of incorrect version labels.

The hybrids store no extra persistent statistics. Their formulas change which existing means are read, but a future policy using them would change its own training history. Offline regret improvements on the original EMA trajectory therefore require independent policy evaluation before any deployment claim.
