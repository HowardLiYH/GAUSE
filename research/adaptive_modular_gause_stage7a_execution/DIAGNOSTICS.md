# How to interpret the architecture diagnostics

The primary decisions are fixed by the eighteen-test family and twenty guards. Diagnostic tables explain behavior; they do not introduce a new success criterion or replace a failed primary comparison.

| Quantity | What it measures | What it does not establish |
|---|---|---|
| Serving activation | Modules included in the pre-feedback complete prediction | Permission for all those modules to learn |
| Training opportunity | Membership in the selected update path; includes zero directions | Actual parameter change or acquired competence |
| Nonzero block change | A stored parameter block actually changed in the commit | Positive learning or retained old knowledge |
| Removal cost | Loss change after zeroing one contribution with route/other weights fixed | A named latent component or semantic specialization |
| Multi-parent useful contribution | Removal exceeds the fixed threshold on at least two observed parent workloads | An independently sufficient/redundant backup predictor |
| Population-best loss | Minimum evaluator loss over allowed complete prediction paths | A route the causal selector can necessarily retrieve |
| Stored historical-path loss | Performance of the majority-final-50 historical path using current parameters | A certified optimal protection assignment |
| Sampled gradient compatibility | Dot-product behavior on selected bounded replay observations | Independent-distribution or finite-step protection |
| Frozen-block change | Effect of applying one block of the actual update with all other blocks held at their prior state | A separately trained frozen-module algorithm or long-run causal retraining effect |

The useful-contribution threshold is `max(.01, .10 × full-path loss)`. Versions and distinct parents are counted separately. Shared-module activation is mandatory by construction; its frequency cannot be evidence of emergent specialization. Removing a whole single-expert predictor (A/B/E/F) is different from removing one residual contribution (C/D).

At every tenth update, the observer evaluates previously observed inactive capabilities. A-GEM's sample diagnostics use its actual historical-route samples. SGD's analogous samples are explicitly **hypothetical observer references**: SGD itself reads no replay. Sampled-conflict fractions condition on sampled rows, whereas independent-probe fractions in the summary table include zero-overlap cases; counts of total, overlapping and sampled observations accompany them. Zero-gradient cases remain identifiable in raw records. These denominators must accompany any comparison.

Frozen-update diagnostics evaluate complete historical functions. In D, the first selected block is the shared module and the second is routed. Their separate loss changes need not add to the joint change; the interaction term is recorded. Reused module outputs avoid redundant forward computation but all compositions, loss evaluations and gradient work remain counted.

The same fixed probes are reused over time. Checkpoints, observations, modules and initializations are not independent environment replications. Primary inference averages the two paired initializations first, then uses twelve environments. Diagnostic summaries are descriptive; no additional significance claim follows from pooling thousands of correlated observations.

The served-versus-best gap detects retrieval failure; historical-path change detects survival of the recorded dependency. D/C additionally differs in three versus six available paths, which affects both selection and the evaluator minimum. No diagnostic removes that confound or demonstrates latent-factor recovery. The shared module is a common dependency, not a redundant backup.
