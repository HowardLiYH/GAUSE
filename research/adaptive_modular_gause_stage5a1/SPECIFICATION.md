# Stage 5A.1: prospectively fixed exploratory offline analysis

Written before calculating new comparative/hybrid results. Stage 5A's failed readiness gate, original adequacy thresholds, data, source, memory split and audit rules are immutable. This follow-up is exploratory because its four candidates were motivated by Stage 5A outcomes. No new neural training, gradients, counterfactual updates or learning trajectories are permitted, including during tests. Tests use numerical fixtures and existing saved states only.

## Evidence and causal timing

Use all 24 delivered Stage 5A trajectories, 120 checkpoints per trajectory (t=10,20,…,1200 completed updates). Two initializations within each of six environments are paired; analyze SGD and A-GEM separately. Read the 14,336-byte packed state, current saved weights, trace and saved reference losses. Reconstruct only the exact original 2,048 evaluator probes from their fixed seed/domain to calculate paired reference uncertainty; verify their means against archived reference losses. No new probe seed, historical data, audit query or sample is introduced.

At each checkpoint, EMA includes the just-completed round's **pre-update** scoring losses. Discovery is reassessed on the **post-update** saved weights and existing eight-example discovery block. Thus comparisons concern current saved parameters and information available **after that round**. They are potential next-query/next-round decisions before additional labels. They are never presented as improvements to the earlier pre-update prediction or allocation. The current observable capability, latest-version pointers and incumbent map are frozen exactly as stored; future schedule entries are not exposed to candidate estimators.

Ranking primary set: every observed capability with a complete eight-example discovery block. Stage 5A's checks occur after the zero-reference warmup as well; confirm this rather than assuming. Unobserved capabilities are descriptive fallback cases, not evidence of competence. Active means the current stored capability, not its parent label: old A0 is dormant when A1 is active.

Matching primary set: checkpoints with all four pointer-selected capabilities observed with eight discovery examples, after the forced first-100-update prefix, and inside a visit (t mod 100 ≠0). This avoids claiming knowledge of the next context at visit boundaries. Report all saved states separately as a secondary diagnostic, including incomplete information and boundaries. A hypothetical same-context decision at an endpoint is explicitly not the actual next task's allocation.

## Four locked candidates

For each expert i/version s let E_i,s be the stored historical EMA and D_i,s the current eight-example discovery mean.

A — EMA: E for every capability.
B — discovery: D whenever eight examples exist, otherwise E.
C — phase: E on the active capability, D on dormant observed capabilities; E fallback if discovery is unavailable.
D — fixed blend: E on the active capability, (E+D)/2 on dormant observed capabilities; E fallback otherwise.

For unobserved versions retain initialized EMA values as an explicitly unobserved fallback, not a measured loss. Candidate functions receive causal estimates/context only, never reference losses. No tuned blend, confidence weighting, learned freshness model, new adequacy rule or post-result candidate is allowed. Report fallback frequency over all requested states and over known states separately. Active-by-definition EMA use in C/D is not an unavailable-data fallback.

Candidate names C/D in **this stage** mean phase/fixed blend; they are not Stage 5A's freshness/audit observers. Consumed audit examples are never read or reused. Existing historical adequacy failures remain unchanged; no retention/transfer certification is issued by this study.

## Relative competence and serving diagnostics

Define Δ=R0−R1 using archived independent evaluator risks, and Δhat=Lhat0−Lhat1. Expert 0 is better when Δ<0. Record signed gap error, |Δhat−Δ|, ||Δhat|−|Δ||, rank agreement/error, selected expert, wrong-selection reference gap, and reference selection regret R_selected−min R. Ties in estimated scores use the inherited seeded uniform selector, shared across candidates at the checkpoint and capability. A reference tie within 1e−12 has zero meaningful ranking error. This ranks the two entire experts; it is not a spatial mixture or learned router.

Fixed reference-gap strata in MSE units: [0,.05), [.05,.15), [.15,.40), [.40,∞). These are descriptive bins, not changed adequacy thresholds. Independently flag |Δ|≤2SE_reference as a near-tie diagnostic, not a confidence assertion. A wrong ranking on a tiny gap and a wrong ranking on a large gap have different regret.

For discovery, compute paired per-example losses ℓ0j and ℓ1j on the same (xj,yj), d_j=ℓ0j−ℓ1j. Record sample variances v0,v1,v_d, covariance c01 and SE_paired=sqrt(v_d/n), versus SE_independent=sqrt((v0+v1)/n). Check v_d=v0+v1−2c01. Positive covariance reduces paired variance; negative covariance increases it. Report both frequencies, zero denominators as undefined, and the empirical frequency with which Δ lies within Δhat±2SE_paired. Do not claim distributional coverage or calibrated intervals for EMA/hybrids, whose temporal covariance is not estimated here.

## Six-map ownership reconstruction

Keep the inherited six balanced assignments (two parents per expert), stable ties and Stage 5A switching penalty .1. For map m and saved incumbent m_old, at the saved pointer p(r):

Jhat(m)=¼Σ_r Lhat_{m(r),p(r)} + .1×¼Σ_r 1[m(r)≠m_old(r)].

Reference J(m) replaces Lhat by archived evaluator losses at those same saved weights/pointers; its optimum is a diagnostic of this one-step cost, not a learning-policy oracle. Save all six estimated/reference costs, selected map, agreement with reference-optimal map, changes from EMA's hypothetical selection, changes from the recorded current map, and current-parent recipient differences. Record map-cost MAE and error in the estimated gain over the incumbent. Assignment regret is J(selected)−min_m J(m), with the same switch penalty for every candidate and reference.

Two timing checks are separate. (1) Reconstruct the **historical EMA allocation** using checkpoint EMA and the incoming map from trace t−2, respecting the forced prefix; verify against trace t−1. This requires no new parameter evaluation. (2) Compare all four candidates as **prospective next decisions**, using post-update weights and the saved current incumbent. Agreement with the last actual allocation is descriptive, not evidence of improved historical decisions. Do not use post-update discovery in check (1).

## Freshness diagnostics and environmental units

Report absolute and comparative errors by update rule, environment, capability/version, expert identity, active/dormant status, current-visit phase and most recent acquisition/recurrence of each capability. Derive phases from the observed trace prefix. Observation age uses the oldest discovery observation; EMA elapsed age is completed rounds since its last scoring observation. Model age is each expert's updates since its last EMA observation; pairwise analyses report both ages and their maximum.

Fixed age bins: 0, 1–10, 11–50, 51–100, 101–300, >300. Report joint elapsed/model-age cells and within-environment dormant-only Spearman associations of absolute EMA/gap error with elapsed age and model-update age. No predictor is fitted. Correlations are descriptive, confounded by workload/learning history, and not independent checkpoint significance tests. Actual wall-clock observation timestamps were not recorded and cannot be substituted for stream age. Each known capability's target relationship is stationary; old A0 evidence remains A0 evidence. These data do not contain deliberately mis-versioned evidence, so they cannot quantify performance under that failure.

First summarize within each initialization, then average the two initialization summaries equally within environment. Report all six paired environmental differences and equal-environment means. Pooled counts are secondary and retain denominators. No confirmatory p-value, post-hoc environmental selection or “best candidate validated” claim is allowed.

## Prospective practical decision criteria

Report each candidate B/C/D separately against A; C/D are the two potential hybrid proposals. Define positive gains as (EMA metric−candidate metric)/EMA metric. If an EMA regret denominator is ≤1e−12, relative gain is undefined; an environment is not counted as a gain unless the candidate strictly reduces positive regret. Undefined values are shown, not treated as perfect performance.

Estimation-only usefulness: dormant absolute MAE is lower in ≥4/6 environments and its equal-environment mean is ≥10% lower, in each update rule. This alone is insufficient for a policy proposal.

A candidate supplies promising comparative decision information only if **all** of the following hold in **both** update rules:

- Mean capability-selection regret is at least 10% lower, with strict reductions in ≥4/6 environments.
- Mean balanced assignment-cost regret on the primary matching set is at least 10% lower, with strict reductions in ≥4/6 environments.
- Gap-estimation MAE does not worsen by more than 5% in the equal-environment mean, and no environment suffers more than a 20% increase in either selection or assignment regret (when the baseline denominator is positive; increases from zero fail this guard).
- Fixed storage fits 14,336 bytes with no additional persistent samples; additional deployable assessment forwards are ≤10% of the inherited prediction/scoring/current/replay **forward** model-example count, excluding evaluator, audit and offline analysis costs. No new backward or parameter update is permitted.

These are prospective practical thresholds for this exploratory follow-up, not formal statistical guarantees. Rank accuracy, gap strata, agreement, absolute MAE and cost remain separate supporting metrics. If B, C or D passes, recommend only a small independently evaluated future policy experiment for review; no experiment is automatically authorized. If no candidate passes, retain EMA as working M2 state and close this particular small-buffer estimator investigation. Do not tune or add another candidate.

## Storage and resource contract

The four candidates are computed on demand from existing EMA/discovery means and current capability metadata. They need **zero additional persistent bytes**. A proposed phase/blend implementation can reuse the existing mean fields, assess dormant capabilities every ten updates, and use a scalar temporary for arithmetic. No four-candidate table is kept by a deployable learner. Paired covariance is an offline diagnostic only; persisting it would need an explicit metadata reservation, not assumed free memory. Maximum temporary loss vectors are 2×8 float64 values plus eight differences (192 bytes), excluding common forward intermediates.

Report incremental model-example forwards for B and dormant-only C/D, including a per-trajectory count. The offline audit also counts exact repeated reference-probe forwards and all reconstruction work. Packed state remains unchanged. Raw logs/tables, regenerated identical evaluator arrays and checkpoint tensors are external analysis artifacts and included in process memory accounting, not deployable memory claims.

Use one worker and one numerical-library thread. All commands, tests, failed attempts and analysis are charged under 7,200 CPU seconds. Conservatively carry Stage 5A's 202.275735 CPU seconds into this ledger, plus a 120-second routine-work allowance; both the new-stage and combined charge will therefore be below the ceiling. Source/configuration and input hashes are locked before the analysis. Preserve all historical files; the old root README is archived exactly before updating the current status. Publish and stop.
