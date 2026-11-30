# Implementation and delivery verification

The study passed 136 tests and a separate read-only reconstruction of every reporting run. The scientific design was locked before profiling/reporting; the analysis code was written afterward to apply that protocol. No outcomes were used to choose seeds, tune delta or alter the decision criteria.

## Tests before reporting

`results/tests_final.txt` records 136 passed in 17.29 seconds: 115 preserved checks plus 21 additions in `tests/test_gate.py`.

The new checks cover:

- The measured-quality bound, zero/full-width margins, inclusive .05 boundary and persistent-identity ties.
- Step-for-step equality of original, competence-only and matching against the inherited implementation.
- Fresh metadata-only balanced seed selection and independent, paired observer batches.
- Exact common A training and independent branch copies.
- Causal serving before target-dependent training assignment.
- Disabling noise probes and shadow diagnostics without changing actual learning.
- The shadow update matching a literal original-winner SGD update on a copy.
- Exact checkpoint resume, identity mismatch rejection and learner-label permutation invariance.
- Phase labels and incumbent definitions, including ties resolved by the most recent recipient.

`math_check.py` independently checks 5,000 general non-saturated score identities, exclusion boundary examples, 100 transformed-loss bounds and 12 prior saved first-B states. It performs zero full training runs.

## Reconstruction after reporting

`verify.py` reads saved artifacts and reconstructs decisions; it does not execute SGD trajectories. Its machine-readable result is `results/verification_final.json`.

| Check | Verified count/result |
|---|---:|
| Unique reporting trajectories | 96 |
| Four-way byte-identical starting checkpoint groups | 24 |
| Paired arm histories identical through 400 pre-drift updates | 48 |
| Decisions, serving, EG and local diagnostics reconstructed | 86,400 rounds |
| Observer counterfactual decisions reconstructed | 172,800 |
| Post-prefix gated quality bounds | 19,200 |
| Maximum gated quality shortfall | .04938641575505698 ≤ .05 |
| Probe events recomputed from their saved weights | 5,184 |
| Recorded discarded shadow assessments | 965 |
| Unique reporting learning updates | 79,200 |
| Previously tracked files byte-preserved | 2,599 |
| Unresolved dispatch budget reservations | 0 |

All raw hashes, complete checkpoint identities, source archive hashes, random tapes, diagnostic batch-generation hashes and summary metrics match. The scientific source digest is `6dec362b265e9d471256707893fc98f1d3ba9de4034385d07fb597c3b7cd0eb5`. The lock timestamp precedes the reporting start lock. All original files are compared to Git blob hashes at `51f759a5b5db2d8ec6be2298b0ec9a08e83f0bfb`.

The reconstruction checks the entire recorded allocation/EMA/affinity chain. It recomputes all frozen evaluation matrices from event weights, but does not independently retrain every neural update or reconstruct per-round observer predictions from unavailable per-round weight checkpoints. Tests separately establish exact baseline gradients, shadow-copy behavior, resume and diagnostic noninterference. This distinction keeps verification claims precise.

The eight PNG figures were visually inspected for readable axes, legends and labels; PDF versions are exported from the same Matplotlib figures. The shadow-plot legend was corrected to include all phases. These are presentation changes only; scientific sources and raw results remain locked.

## Resource accounting

Profile CPU: 9.008708 seconds. Reporting CPU: 108.273674 seconds. Combined worker CPU: 117.282382 seconds, against the 7,200-second ceiling. Reporting wall time: 62.8354 seconds. Two workers each use one numerical thread. The maximum recorded worker RSS is 84,541,440 bytes (80.625 MiB).

The runner includes actual observer and shadow computation in worker CPU. Per-run tables separately expose parameter storage, gradient examples, forward/backward arithmetic proxies, probe examples, shadow gradients, shared-prefix cost and amortized tail cost. Shared prefixes are physically executed once per four-arm cell. The ledger has no interrupted or unmeasured dispatches. Tests, analysis, verification and editing overhead are not included in the runner CPU figure.

## Delivery integrity

The additive `DELIVERY_MANIFEST.json` covers this checkpoint's source, documentation, logs, raw data, tables and figures, excluding itself and ignored caches. Verify with:

```sh
.venv/bin/python -m research.quality_gate.verify --delivery
```

All earlier checkpoint manifests and research files remain untouched. This stage is an experiment on a candidate selection rule; it does not replace the upstream GAUSE implementations or authorize subsequent experiments.
