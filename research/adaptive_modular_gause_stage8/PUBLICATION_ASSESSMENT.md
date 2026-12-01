# Publication readiness and proposed paper structure

| Route | Current assessment | Evidence available | What is still missing |
|---|---|---|---|
| Reproducible technical report | **Supportable now**, subject to normal author review | Locked protocols, raw failures and positives, exact baseline checks, source locks, reproduction packages, resource ledgers and mathematical counterexamples. | A coherent manuscript, author/contribution and licensing review, polished reproducibility instructions and external reproduction. Do not imply peer review has occurred. |
| Empirical mechanism / architecture study | **Promising framing; not yet a strong general empirical claim** | Controlled segmentation and allocation comparisons; sampled-versus-independent protection diagnosis; positive routing/contribution measures without joint success. | One meaningfully different benchmark, strong applicable external baselines, transparent selection history and scope-limited conclusions. Additional benchmarks may be required by a venue; the proposed single study is not a guarantee of publication. |
| Genuinely novel continual-learning algorithm paper | **Not supported** | Adaptations of known architecture/protection ingredients; some endpoint gains. | A clearly distinct method, useful advantage over strong comparators across independent conditions, and ablations isolating its contribution. Those are not supplied by renaming C or combining established modules. No new algorithm development is authorized here. |
| Mathematical/theoretical paper | **Not supported** | Exact historical counterexamples and a clear activation/exposure/interference framework. | A nontrivial theorem with assumptions, proof and consequences beyond union probabilities, Taylor expansions, projection geometry and existing overlap/CL-MoE theory; finite-sample and hard-routing behavior would require real new analysis. No such theorem is claimed. |

## Proposed title and central question

Working title: **“Sparse Prediction Is Not Learning Isolation: A Resource-Constrained Study of Modular Continual Learning.”** This is a provisional empirical framing, not a claim to have invented the distinction or proved sparse models generally fail.

Question: **When does modular computation isolate learning sufficiently to retain recurring capabilities under fixed parameter, evidence and computation budgets?**

The present answer is conditional: the tested systems can form useful groups, share contributions and exploit input-dependent paths without satisfying their full prediction/retention criteria. We have evidence of a gap between organization and retention, not a universal causal explanation for that gap.

## Concise manuscript outline

1. **Question and scope.** Separate historical GAUSE from the later modular investigation; state selection history and the absence of validated superiority.
2. **Definitions and prior art.** Grouping versus competence, activation versus allowed/actual changes, contribution versus redundant capability; overlap and protection assumptions.
3. **Experimental contract.** Information flow, whole-expert and modular controls, update rules, memory/parameter/work accounting, prospective decisions and conditional inferential units.
4. **Main architecture evidence.** C/F and C/E, preserved D results, G/H and fixed-path diagnostics; report all failed primary gates alongside positive endpoints.
5. **Mechanistic diagnostics.** Exposure, shared dependencies, route changes, sampled/independent gradients and finite-step changes. Label exploratory analyses and avoid causal overreach.
6. **Independent validation.** The proposed CLEAR-based study if separately approved and completed; report failures without replacing candidates or thresholds.
7. **Limitations and implications.** Small models, observed contexts, frozen features if used, adaptive program selection, one real-data benchmark, computation differences, and no world-model/control evidence.

Appendices hold the historical counterexamples and full research chronology, rather than forcing every abandoned mechanism into the central narrative. The [evidence matrix](EVIDENCE_MATRIX.md) and [claim matrix](CLAIM_MATRIX.md) are the manuscript's traceability map.

## What would change the assessment

A replicated, practically useful C/F effect with retained old capabilities would support a scoped granularity result. A result against E but not replay baselines would support an architectural comparison, not state-of-the-art usefulness. Strong old-version retention without prediction benefit would be a trade-off, not success under a prediction-led criterion. A negative independent result would narrow the contribution to a reproducible failure/mechanism study and should be published as such.

Even a positive result on one CLEAR adaptation would not validate a universal algorithm, semantic specialization, autonomous task discovery, end-to-end visual representation learning, robotics, learned dynamics or control. Those are different claims with unperformed tests. The future study may improve the empirical paper's readiness; it does not create algorithmic or theoretical novelty retroactively.
