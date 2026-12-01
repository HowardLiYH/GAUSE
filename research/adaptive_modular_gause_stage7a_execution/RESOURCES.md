# Stage 7A measured resources

**The completed study charged 1,123.789778 CPU seconds (18.73 CPU minutes), including the 180-second design/routine allowance, below the 7,200-second ceiling.** All twelve preflight configurations and all 288 reporting trajectories ran. No arm, diagnostic or endpoint was dropped to fit the budget.

[Full ledger](results/resource_ledger.jsonl), [per-trajectory counts](analysis/resources.csv), [preflight gate](verification/preflight.json), [last entry check](verification/reporting_entry_check.json), [state layout](configs/memory_layout.json), [scratch and continuation checks](verification/preflight_checks.json).

## Charged CPU and prospective gate

| Operation | Charged CPU seconds |
|---|---:|
| Design/routine allowance | 180.000000 |
| Initial 10 tests | 0.573824 |
| Expanded 12 tests | 0.789710 |
| Complete twelve-configuration preflight | 26.398855 |
| Baseline/continuation/scratch and extra checks | 13.617934 |
| Final 15 tests | 0.740662 |
| Preflight verification | 0.740501 |
| CPU gate | 0.080903 |
| Source freeze/imports | 10.877026 |
| All twelve analysis-input checks | 1.016254 |
| Reporting entry check | 0.027466 |
| 288 reporting trajectories | 644.563994 |
| Primary and diagnostic analysis | 6.321353 |
| Independent raw verification | 226.457376 |
| Three figures (PNG and PDF) | 11.092994 |
| Read-only interval/decision publication audit | 0.490926 |
| **Total** | **1123.789778** |

Scientific subprocess user-plus-system CPU is charged by the budget launcher, including imports, diagnostics and serialization. The 180-second allowance covers prior design and routine local operations; publication formatting, link/hash inspection and Git transfer are not measured learner computation. Every recorded scientific command exited successfully. Development test runs expanded from ten to twelve to fifteen cases; no failed experimental result was discarded.

The measured worst preflight trajectory was **2.555641 CPU seconds**. The approved gate used charged-to-date + 2 × 288 × worst-preflight + 1,200 analysis reserve = **2,894.910702 seconds**. A final live entry check included intervening setup charges and also passed. The runner enforced the live ceiling with the analysis reserve throughout reporting. Reporting itself charged **644.563994 seconds**, with **673.323919 seconds wall time**. Its largest observed trajectory was 3.327377 CPU seconds.

The setup used one worker with OPENBLAS/OMP/MKL/VECLIB/NUMEXPR thread-limit variables set to one. Native thread-pool introspection was unavailable (`threadpoolctl` not installed); the recorded environment is a configured limit, not an independent measurement of every library thread. No GPU or cloud service was used.

## Equal persistent learning state and measured temporary state

- Every architecture has exactly **448 float64 expert parameters = 3,584 bytes**. Learned router and additional head parameters: **zero**.
- Each has exactly **14,336 bytes** of evidence and manager state, including versions, historical paths, routing EMA, counters, replay and discovery/audit buffers. The **115 observation slots** are preserved. Total numeric persistent learner payload: **17,920 bytes**.
- Fixed program/configuration objects, interpreter and library allocations are process overhead. Read-only evaluators and stored research artifacts are separate from learner-accessible memory and are accounted separately.
- All twelve checkpoint continuations measure scratch. The largest total traced Python-plus-NumPy step peak, conservatively including the input packet, is **45,121 bytes**, below **65,536 bytes**. Assessment peak is at most **15,166 bytes**. Entire initialization tracing, including persistent allocations, peaks at **20,727 bytes**. NumPy allocation-domain visibility is tested.
- These are measured maxima over the approved preflight checks, not a proof bounding every possible future input. Native numerical-library workspace is not fully represented by allocation tracing and remains in process RSS.

The reporting subprocess peak RSS is **126,910,464 bytes**; the independent verifier peaks at **246,611,968 bytes**. Each trajectory's `peak_rss_bytes` is a cumulative process high-water mark because trajectories share a process. These values cannot identify isolated architecture-specific memory use. Full process peaks for all commands are in the ledger.

## Actual computation and timing

Means below average the 24 reporting trajectories per architecture/rule. CPU covers the complete experiment pipeline, including evaluators, saved-state diagnostics and compression. It is **not learner-only training latency or deployment throughput**. A unit-example count is a hidden unit processed for one example; it is a transparent work proxy, not an exact hardware FLOP count.

| Architecture | CPU/run SGD | CPU/run A-GEM | Current backward unit-examples | A-GEM historical backward unit-examples | Complete quality-path examples | A-GEM learner composition additions |
|---|---:|---:|---:|---:|---:|---:|
| A | 1.832378 | 2.004880 | 614,400 | 528,000.000 | 9,600 | 0.000 |
| B | 2.008531 | 2.125970 | 307,200 | 177,109.333 | 19,200 | 0.000 |
| C | 2.546808 | 2.735186 | 307,200 | 169,569.000 | 57,600 | 265,198.792 |
| D | 2.479646 | 2.716114 | 307,200 | 202,245.333 | 28,800 | 164,757.000 |
| E | 2.143046 | 2.209212 | 307,200 | 211,268.000 | 19,200 | 0.000 |
| F | 1.933145 | 2.055872 | 307,200 | 215,754.000 | 19,200 | 0.000 |

All arms execute 307,200 all-module quality-forward unit-examples. C has six possible complete paths, D three, B/E/F two and A one. Reusing module outputs reduces duplicate forward work but does not eliminate complete-path loss evaluation. Current/replay forward work, historical rows, audit refresh, assessment, map/path objectives, projections and module update opportunities are also explicitly recorded. Observer forward/backward units, path/removal examples and frozen-block hybrid evaluations have separate columns; these costs are included in total CPU.

C/F full-pipeline CPU overhead is approximately **31.7% under SGD and 33.0% under A-GEM**; C/E A-GEM overhead is **23.8%**. C can have less historical backward work than F while consuming more total CPU. Extra route composition, module calls and diagnostic overhead prevent sparse activation or a backward count from establishing lower overall cost. This study does not isolate the contribution of each operation to wall time.

## Artifact storage and reproducibility

- `results/preflight`: 120 files, **20,014,026 bytes**.
- `results/reporting`: 2,880 files, **482,302,776 bytes**.
- `analysis`: 17 files, **5,821,946 bytes**.
- `figures`: 6 files, **322,983 bytes**.

Compressed raw artifacts preserve every approved reporting trajectory, trace, checkpoint, gradient record and diagnostic. Storage is research output, not memory made available to a learner. Package-level file hashes are recorded in [verification/artifact_manifest.json](verification/artifact_manifest.json). [Reproduction instructions](REPRODUCE.md) retain originals and require a separate copy for any independently requested rerun.
