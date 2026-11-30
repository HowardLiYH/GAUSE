# Final diagnostic verification

Verification completed on 30 November 2026. Scientific code and protocol were locked before the 24 reporting trajectories. Analysis and documentation were completed afterward and are covered by delivery hashes.

| Check | Result |
|---|---|
| Combined previous and new tests | 171 passed, including 13 new tests |
| Compatible reused controls | 96; zero retrained |
| New trajectories and actual updates | 24; 19,200 post-prefix commits |
| Exact common A checkpoint copies | 24 verified |
| Conceptual rounds reconstructed | 21,600 |
| Fresh-assessment choices and batch digests reconstructed | 19,200 |
| Evaluation matrices recomputed | 1,296 |
| Assessments recomputed from saved model states | 960 |
| Changed/unchanged pairs identical before drift | 12, excluding CPU timing fields |
| Independent statistical reconstruction | 256 paired comparison rows, four comparators, 64 stratified resamples and all decision gates |
| Historical files byte-preserved | 4,316 at prior commit a3cb548c7b1196d795464cb9ebbe93af76fd276d |
| Experiment budget | 45.819 new CPU seconds; conservative cumulative charge 555.791 / 7,200 seconds |

The new tests cover equivalence with the original utility rule when supplied identical data; literal candidate SGD; rejected-candidate isolation; deterministic fresh independent data; absence of unseen/future information; unchanged FIFO and causal serving; mandatory negative-utility updates; observer noninterference; identity permutation; and exact checkpoint resume. Existing tests retain the earlier mechanism checks. These tests verify the declared implementation contract; they do not prove scientific superiority or universal correctness.

Raw verification reconstructs serving from old EMA, objective calculations, selections, counts, FIFO contents, frozen affinity, random tapes and event metrics. It verifies saved source and record hashes, sampler draw identities and prefixes. It recomputes assessment matrices at the saved model checkpoints, rather than claiming every intermediate model weight was separately archived. Both before/after candidate assessment matrices and choices are saved each decision. [Full reconstruction result](results/verification_final.json).

The separate statistics implementation starts from run summaries, averages initialization pairs within environments, and independently computes t intervals and all stratified samples. [Statistical result](results/statistics_verification.json).

Post-run analysis initially encountered a local variable-shadowing error; the first statistics-script adaptation had an import error; and an offline-report script initially tried to slice the phase dictionary. These were corrected only in unlocked analysis files. They did not alter scientific sources, raw trajectories, experiment choices or results, and caused no training reruns. A misleading inherited plot-axis label was corrected from FIFO to fresh assessment. All ten final PNG figures were visually inspected for labels, legends, clipping and consistency with their tables.

The [consolidation verifier](../final_reassessment/verify.py) checks delivery hashes, historical preservation, evidence provenance, local documentation links, table dimensions, critical effect sizes and the algebraic/offline records. It does not initiate training. [Delivery manifest](DELIVERY_MANIFEST.json).
