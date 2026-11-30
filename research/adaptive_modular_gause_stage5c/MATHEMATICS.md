# Stage 5C mathematical specification

**Final-review correction:** the unrestricted objective separates, but the inherited *whole-map* incumbent rule is not a per-coordinate incumbent rule. The qualified switching statement below corrects the prospective specification; the exact earlier document and diagnostic helper are archived, and the correction is recorded in [TIE_CORRECTION.md](TIE_CORRECTION.md). Runtime enumeration and every reported trajectory are unchanged.

The intervention changes which ownership maps are allowed. It does not change what the estimated losses mean or how an expert learns.

Let r ∈ {0,1,2,3} index parent workloads and i ∈ {0,1} denote persistent expert identity. C is a 2×4 matrix of current EMA losses, m is a length-four ownership vector, o is the incumbent vector, and τ≥0 is the fixed switching coefficient. At one allocation decision these are fixed numbers. The objective is

J(m;C,o) = (1/4) Σᵣ C[mᵣ,r] + (τ/4) Σᵣ 1{mᵣ≠oᵣ}.

The calibration benchmark obtains the A-parent column from its latest observed A-version pointer. Five capability records do not create five ownership slots.

## Feasible sets and counts

Each workload has two labeled choices, giving 2⁴=16 total maps. A balanced map selects exactly two of the four workloads for expert 0: binomial(4,2)=6. Requiring both experts to own at least one removes precisely 0000 and 1111, giving 16−2=14. Thus F_balanced ⊂ F_nonempty ⊂ F_all. Labels matter: complementing a map exchanges expert identities and is another map.

For the **same C and o**, every minimizer available to the smaller set is available to the larger one. Consequently

min_F_all J ≤ min_F_nonempty J ≤ min_F_balanced J.

This is a same-state optimization statement. It does not compare minima obtained after different policies have trained different parameters or collected different EMA histories.

## Unrestricted decomposition and switching threshold

Write jᵣ(i)=C[i,r]+τ1{i≠oᵣ}. Then J=(1/4)Σᵣ jᵣ(mᵣ). With no coupling constraint, each term can be minimized separately. For incumbent i=oᵣ and challenger k=1−i, their costs are C[i,r] and C[k,r]+τ. The challenger strictly wins exactly when

C[k,r]+τ < C[i,r], equivalently C[i,r]−C[k,r] > τ.

This is the condition for **strict per-workload preference**, not a necessary condition for every observed ownership change under the inherited global tie rule. If the entire incumbent map is a minimizer, it is retained. If some workload strictly prefers a challenger, the incumbent whole map is no longer optimal; the remaining minimizing maps are ordered lexicographically by persistent identity. A different workload at exact equality can then switch from incumbent 1 to challenger 0 without a strict improvement. Thus “every challenger must reduce estimated loss by more than τ” needs this qualification; applying it unconditionally would silently change the historical tie semantics.

The exact separable implementation is: compute each workload's minimum penalized cost; retain o if it attains every coordinate minimum; otherwise choose the smallest persistent identity among each coordinate's minimizing choices. This agrees with unrestricted enumeration in exact arithmetic. Floating-point summation can distinguish sub-ulp mathematical ties, so exact-tie verification uses representable integer/binary costs; runtime keeps the inherited enumerated arithmetic for full baseline parity.

For a concrete mixed-tie counterexample, take τ=1, o=(1,1,0,1), C[0,:]=(0,0,0,2) and C[1,:]=(2,1,2,0). Workload 0 strictly prefers expert 0 (cost 1 versus 2); workload 1 ties (cost 1 for either keeping 1 or switching to 0). The old whole map is not optimal. Both (0,1,0,1) and (0,0,0,1) minimize J, so the historical lexicographic rule chooses (0,0,0,1). Workload 1 switches despite an estimated-loss reduction exactly equal to τ. When no other workload strictly improves, the whole incumbent remains optimal and is preserved.

## Hard balance can exclude useful assignments

For τ=0, take C[0,:]=(0,0,0,1) and C[1,:]=(1,1,1,0). Map 0001 has zero estimated loss. Every balanced map must move at least one of the first three workloads to expert 1, so its minimum is 1/4. Nonempty and unrestricted sets admit 0001. This establishes a possible restriction cost; it does not prove that these numerical costs are attainable or stable in a particular neural benchmark.

## Competence selection can starve future competence

Consider an illustrative learning system in which expert 0 has loss .2 on every workload and cannot improve, while expert 1 initially has loss 1 and could reach .01 after ten updates on a workload. Initially unrestricted selection chooses 0000 for τ=0 (and keeps it for any positive switching cost). If untrained expert 1's loss remains 1, it never receives those updates. An allocation that invests ten updates could eventually be better. These stipulated learning curves are a counterexample to a general future-optimality claim, not a simulated or observed neural result.

Nonempty ownership prevents an all-zero ownership count but does not guarantee timely training: an expert owning only D gets no gradient while a long A visit is active. Conversely, zero ownership does not remove an expert, and serving remains independent. Changed estimated costs can later return ownership to the idle expert.

## What the objective cannot establish

Current estimated loss is neither expected marginal learning benefit nor parameter capacity. Optimizing it does not bound forgetting, ensure sufficient exploration, predict cross-task interference, or guarantee recovery after a version change. EMA staleness and estimation noise further separate C from current population loss. Lower J, balanced task counts, unequal task counts and actual update counts must therefore be evaluated separately from future prediction and retention. The paired experiment tests those consequences under two fixed benchmark contracts; it does not introduce a capacity-aware algorithm.
