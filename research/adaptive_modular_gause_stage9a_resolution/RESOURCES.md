# Stage 9A measured resources

The authoritative cumulative total, including prior stopped attempts and final verification/publication charges, is in [resource_summary.json](results/resource_summary.json), derived from the preserved [ledger](results/resource_ledger.jsonl). The ceiling remains **28,800 CPU seconds**. CPU time sums worker time; it is not wall time. Existing routine inspection/documentation allowances are retained rather than resetting the ledger.

## Gates and actual work

The bounded crop diagnosis charged 7.60 CPU seconds, below 300. All 96 parity cases passed unchanged numerical tolerances. The historical-path extraction projection was 587.23 CPU seconds including prior feature charges and allowance, below 2,400. Actual test extraction charged 276.45 CPU seconds and peaked at 859,144,192 bytes RSS. The 6,000-second full-regeneration fallback was unused.

All 204 development trajectories charged 89.07 CPU seconds, below the 4,800 development cap. All seventeen complete preflights charged 190.47 CPU seconds; independent preflight reconstruction charged 23.33. The reporting gate was `1541.983024 + 10 + 2*408*14.965729 + 3600 = 17364.017888` CPU seconds, below 28,800. The factor of two and final-analysis reserve were retained. [Frozen gate](verification/reporting_resource_gate.json).

The single complete 408-run reporting launch charged **4,743.604281 CPU seconds**: 4,673.222693 in descendants and 70.381588 in the launcher. Wall duration was **2,408.42 seconds**. At most two workers ran concurrently, each with one numerical thread. Peak monitored reporting process-family RSS was **903,413,760 bytes**. [Worker thread check](verification/reporting_worker_threads.json). Independent reconstruction added **697.35 CPU seconds**; frozen statistical analysis added 11.48 and separate statistical verification 7.15. Read-only descriptive analyses, final preservation checks and bulk publication are additional ledger entries. No model was retrained for these checks.

## Memory and computation

All full-width nonlinear heads contain **66,240 float32 parameters / 264,960 bytes**. H contains 57,960 / 231,840, and linear ER 22,649 / 90,596. These are head parameters, not the encoder-plus-head system. The released frozen encoder contains **23,508,032 parameters / 94,032,128 bytes**, plus 212,904 buffer bytes. Its historical pretraining computation is inherited and unavailable; it is not counted as zero. Locally generating missing test vectors is charged here.

The reservoir reserves exactly **120 × 8,256 = 990,720 bytes**. Complete persistent manager use, including reference/correlation vectors, RNG state, counters and conservative scalar bookkeeping, peaks at **1,525,555 bytes**, below 2 MiB. Measured reporting scratch peaks at **2,518,160 bytes**, below 8 MiB. Independently measured initialization scratch peaks at 1,790,488 bytes. Current packets count toward scratch; external dataset storage and offline checkpoints are not free learner-accessible memory. Native-library workspaces are separately covered by the **2 GiB process RSS** gate. The largest scientific analysis RSS was 1,486,045,184 bytes, also below that bound; the final summary includes any later publication peak.

| Configuration | Mean complete CPU seconds | Mean learner CPU seconds | Peak scratch bytes | Manager bytes |
|---|---:|---:|---:|---:|
| A_sgd | 8.384 | 6.079 | 1858608 | 995602 |
| A_agem | 14.496 | 12.038 | 2386930 | 995638 |
| B_sgd | 8.939 | 6.519 | 1461777 | 995651 |
| B_agem | 14.940 | 12.397 | 2125551 | 995687 |
| C_sgd | 9.700 | 6.916 | 1333289 | 995807 |
| C_agem | 15.638 | 12.719 | 2128708 | 995843 |
| E_sgd | 8.957 | 6.543 | 1461777 | 995651 |
| E_agem | 14.849 | 12.311 | 2125771 | 995687 |
| F_sgd | 8.671 | 6.251 | 1461873 | 995641 |
| F_agem | 15.045 | 12.426 | 2125822 | 995677 |
| H_sgd | 9.960 | 7.032 | 1200649 | 995806 |
| H_agem | 15.923 | 12.856 | 1929890 | 995842 |
| ER | 9.928 | 7.468 | 2253456 | 995635 |
| DER++ | 10.427 | 8.018 | 1988512 | 995635 |
| ER-ACE | 9.925 | 7.506 | 2253691 | 995635 |
| PVBF-D | 10.045 | 7.620 | 2518160 | 1525555 |
| linear-ER | 8.620 | 6.228 | 819452 | 995611 |

Complete timings include input handling, predictions, evidence scoring, updates, replay, memory tracing, evaluator diagnostics, compression and serialization. Learner-only times are in [resources.csv](analysis/resources.csv). C/F complete-time ratios are about **1.119 for SGD and 1.039 for A-GEM**; these are study-pipeline costs, not production latency estimates.

All modules are evaluated to obtain common EMA evidence even when only one path is served. C and F have equal recorded hidden-unit/example work under each rule: 1,519,824 for SGD and 2,986,704 for A-GEM per trajectory. Recorded affine operations, matching-map counts, path work, replay accesses and actual block updates complement CPU measurements. These counters are structured workload diagnostics, not an exact FLOP census. The composition-addition counter describes current prediction/scoring additions; replay also materializes complete-path caches and its cost is included in measured CPU. Linear ER's zero hidden-unit counter means no hidden layer, not zero computation.

All seventeen preflights used the full twenty-episode, ten-context workload, 1,993 packets, full evaluator sizes and the same serialization/diagnostic path as reporting. No matrix, diagnostics, guard set or baseline was reduced to fit resources.
