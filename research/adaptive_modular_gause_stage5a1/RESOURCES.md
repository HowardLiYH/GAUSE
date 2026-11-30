# Resource accounting

One worker and one numerical-library thread; CPU only. The new Stage 5A.1 charge at delivery is **148.006 CPU seconds**, including a conservative 120-second allowance for routine reads, editing and publication. The ledger also carries the prior Stage 5A charge of **202.275735 seconds**, giving a combined **350.281 seconds** before the final static wrapper exits. Both interpretations of the 7,200-second ceiling are comfortably satisfied. [The append-only ledger](results/resource_ledger.jsonl) is authoritative for its final small additional command charge.

No new training, counterfactual parameter updates, optimizer steps, audit queries or sample identities were used. The exact prior evaluator probes were regenerated to compute paired uncertainty, not replaced with newly sampled probes. Tests use numerical fixtures only.

## Offline scan work

| Item | Count |
|---|---:|
| states | 2,880 |
| capability_states | 14,400 |
| known_capability_states | 12,000 |
| matching_primary_states | 1,944 |
| discovery_forward_examples | 192,000 |
| evaluator_forward_examples | 58,982,400 |
| historical_map_checks | 2,880 |
| reference_losses_checked | 28,800 |
| paired_variance_checks | 12,000 |
| new_updates | 0 |
| new_samples | 0 |
| audit_reads | 0 |

The scan process peaked at **90,767,360 bytes RSS**. Verification/summarization process peaks and actual CPU time are logged per command. These include external checkpoint/probe arrays, output tables, Python/runtime overhead and temporary forward arrays. They are not represented as a 14 KB executable process.

## Proposed estimator storage and work

All 24 archived arrays retain 120×14,336 evidence bytes and 120×2×224 model parameters; their contents and hashes remain unchanged. On-demand phase/blend estimates read existing EMA, discovery means, version identities and current capability. Additional persistent statistics/samples: **0 bytes**. The packed allowance remains **14,336 bytes**, with model parameters and existing common engine state separately counted as in Stage 5A. The four-candidate offline table is an external analysis artifact, not a deployed cache. Paired covariance is an offline diagnostic; no new covariance field is stored.

Per 1,200-update trajectory, full discovery reassessment costs 8,000 model-example forwards; dormant-only phase/blend reassessment costs 6,080. Both use the existing eight-example discovery blocks at ten-update intervals, no new labels/backwards/updates. Pairwise loss-vector arithmetic uses up to 192 temporary bytes in addition to ordinary forward intermediates.

The largest prospective incremental forward fractions, relative to the **instrumented inherited learner**, are 9.26%/8.26% for discovery under SGD/A-GEM and 7.04%/6.27% for phase/blend. The denominator includes current prediction, pre/post scoring, current-gradient forwards and any replay forwards, but excludes evaluator/audit/discovery costs. It includes a nonserved-expert prediction and post-update score used for diagnostics. A minimal SGD learner dropping those diagnostic forwards would have 57,600 rather than 86,400 common forward examples; 6,080/57,600 = 10.56%. This secondary accounting qualification is not substituted into the locked gate and does not rescue its failed outcome.

[Exact per-run resource table](results/tables/resources_by_run.csv) · [Packed layout inherited unchanged](../adaptive_modular_gause_stage5a/verification/layout.json).

The independent verifier recomputed numerical rows and cost formulas without a learner update. No failed scientific command or discarded analysis run occurred. The optional separate-output reconstruction utility is supplied for reproduction and was not executed as an extra analysis during delivery.
