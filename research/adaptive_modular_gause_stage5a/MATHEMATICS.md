# What the state estimates mean

For expert i with current parameters θᵢ,t, version s and its stored discovery observations Dₛ, define ℓⱼ=(fθ(xⱼ)−yⱼ)². The estimate concerns **today's weights on previously observed inputs and the targets of that exact version**:

Lhatᵢ,s,t = (1/n) Σⱼ ℓⱼ.

A0 targets are never relabeled as A1. A0 can remain an inactive protection requirement during A1 learning. Historical EMA Cᵢ,s contains pre-update scoring losses from the last times s appeared; it need not describe the current parameters after other updates. Reassessment addresses this parameter mismatch. It cannot make eight stored examples representative of the entire distribution.

Descriptive sample variance and standard error are

v = Σⱼ(ℓⱼ−Lhat)²/(n−1),    SE = sqrt(v/n).

The rule Lhat+2SE≤ε is a conservative *heuristic declaration*, not a 95% confidence guarantee. Squared errors are unbounded; samples are reused over time; checkpoints are dependent; declaration events select model/evidence combinations. Even though assessment examples never train the models, independence assumptions for repeated adaptive certification require care. A once-opened audit block is no longer fresh independent evidence for another decision.

The causal zero reference Zₛ is the mean square of the first 64 scoring targets for s, frozen without consulting evaluation. Adequacy threshold εₛ=.5Zₛ; .25Zₛ and .75Zₛ are fixed sensitivities. Reference adequacy uses an independent 2,048-example evaluator loss Rᵢ,s,t≤εₛ. This is a finite-probe label, itself uncertain near the boundary, not exact true risk. Evaluator SE and distance-to-threshold diagnostics quantify that limitation; no alternative threshold is chosen.

Observation age t−1−min observation timestamp measures old data. Assessment age t−last assessment time measures elapsed rounds. Model-update age revisionᵢ,t−assessed revisionᵢ measures changed parameters, which can differ from elapsed rounds when the other expert learns. Cached evidence revision also matters if the FIFO changed after assessment. Age flags describe evidence; they do not prove its predictive error is large. In this fixed-version benchmark old data can still follow the correct distribution, so age-based abstention may discard useful evidence.

For an eligible state, a false adequate declaration is `declare adequate AND R>ε`. The false-declaration fraction divides these errors by **all adequate declarations**. Detection divides correct adequate declarations by **all independently adequate eligible states**, including abstentions in that denominator. A low false-declaration fraction with low detection is not successful state estimation. Incorrect inadequate declarations are separately counted; both positive and negative information matter.

Population capability minᵢ Rᵢ,s and causal served risk R_server,s are different. Serving gap is their nonnegative difference. A ledger may estimate either expert correctly while the inherited EMA router chooses the worse expert; this observer study makes no routing intervention.

For unknown A context with equally likely old/new functions and identical observed inputs, conditional expected MSE of any prediction a is

.5(a−f₀)²+.5(a−f₁)² = (a−(f₀+f₁)/2)² + (f₀−f₁)²/4.

The second term persists even for the optimal average predictor. Here E[(f₀−f₁)²]=2−sqrt(2), so the ideal integrated irreducible error is (2−sqrt(2))/4+.01≈.15645 including observation noise. This identity explains ambiguity; the frozen-state diagnostic measures the actual learned predictor, which need not attain this lower bound. Unknown queries are never version certified or supplied as extra training.

A-GEM protects the average replay gradient locally: for current gradient g and normalized historical gradient u, d=g−min(0,gᵀu)u. Then dᵀu≥0 (up to numerical rounding). Positive scalar norm clipping preserves that halfspace condition. This is a first-order aggregate statement, not a guarantee about every version's finite-step loss. It is inherited as a common foundation, not improved by M4 in this study.
