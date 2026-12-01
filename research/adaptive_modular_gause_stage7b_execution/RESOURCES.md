# Stage 7B resource accounting

The same [CPU ledger](results/resource_ledger.jsonl) carries forward **193.953552 seconds** from the approved diagnosis/design stage, including its 180-second design/routine allowance. Every execution-stage scientific subprocess is charged measured child user plus system CPU, including failed test invocations. One worker and one numerical thread are used. No GPU or cloud resources are needed.

## Prospective gate and exact payloads

The complete sixteen-configuration preflight's slowest trajectory took **5.489349 CPU seconds**. At the gate, the ledger held **271.509443 seconds**. The approved calculation was:

`271.509443 + 2 × 384 × 5.489349 + 1200 = 5687.329475 < 7200`.

This is a conservative execution forecast, not the eventual consumed CPU. The 1,200-second reserve protects analysis and final verification. The runner checks the live remaining allowance before each reporting trajectory, and the wrapper imposes an OS CPU limit. No arm, observer or probe is omitted to meet this ceiling. [Exact gate artifact](verification/preflight.json).

| Arm | Parameter count | Parameter bytes | Evidence/manager bytes | Optimizer state bytes |
|---|---:|---:|---:|---:|
| A–F | 448 | 3,584 | 14,336 | 0 |
| H | 392 | 3,136 | 14,336 | 0 |
| G | 444 | 3,552 | 14,336 | 0 |

G's 444 parameters comprise 392 expert and 52 gate weights. It meets the common ceiling but does not exactly match C's expert capacity or H's total parameters. All 115 observations and their 112-byte record layouts survive the 175-byte reserved-metadata extension. No capacity reserve is repurposed as an additional cache or old model.

All sixteen configurations passed separate traced initialization, assessment and 100-step continuation memory checks. The maximum Python-plus-NumPy temporary peak including the input packet is **53,308 bytes** (G/A-GEM), below the **65,536-byte explicit-array ceiling**. NumPy allocation visibility is independently tested. Counting Python objects too is conservative for explicit numerical arrays. Native-library allocations that Python tracing cannot see are covered only by reported process RSS; no false total-process 64 KiB claim is made.

## What the counters mean

[Per-trajectory resources](analysis/resources.csv) include learner forwards/backwards, route objectives, assessment/audit work, gate/scoring operations, grouped dispatch, projections, observer operations, timings and artifact sizes. G performs genuine two-module dispatch for causal prediction; its quality scoring and research observer evaluate complete path families and therefore use dense expert computation.

For every gate-forward example the affine layer uses 48 multiplications and 48 additions including bias. `rank_comparators` counts the five four-way sorting-network comparators; score/ID comparisons are also recorded. Ordering the final selected IDs adds one pair comparison, reported as `selected_id_ordering_comparisons`. Selected-softmax and weighted composition examples are recorded separately.

`gate_gradient_outer_products` denotes the **two nonzero selected-row contributions per example**, not the numerical cost of the implemented dense matrix multiply. The actual gate backward evaluates a four-row matrix product; `actual_dense_router_gradient_multiplications` counts **48 × the number of backward examples**. It also performs four row reductions for biases. Zero entries are not assumed to make a dense BLAS call free. Observer gate work is reported separately and can be derived from its own backward-example counts.

Two selected experts per input can give a four-expert union in a minibatch. G therefore has 196 active expert coordinates plus 52 gate coordinates for a single input, while an update can involve all 444 permitted coordinates. Replay adds its own rescoring and gradient work. Sparse serving does not establish reduced total learning cost.

`prediction_cpu_seconds`, `learning_cpu_seconds`, `assessment_cpu_seconds` and `observer_cpu_seconds` label instrumented parts of the full pipeline. `quality_scoring_nested_cpu_seconds` is **inside** learning time and must not be added again. Setup, serialization and runner overhead are included in full-trajectory CPU. Process RSS is a cumulative high-water mark within a shared process, not an isolated per-arm memory benchmark. Analysis/figure CPU and storage are reported separately from the model payload.

## Measured reporting runtime

| Arm | SGD CPU / trajectory | A-GEM CPU / trajectory |
|---|---:|---:|
| A | 1.8540 s | 2.0028 s |
| B | 1.9624 s | 2.0923 s |
| C | 2.5074 s | 2.6723 s |
| D | 2.4391 s | 2.6264 s |
| E | 2.0318 s | 2.1496 s |
| F | 1.9254 s | 2.0580 s |
| H | 2.4682 s | 2.6379 s |
| G | 5.0546 s | 5.3116 s |

Reporting consumed **1,004.840433 CPU seconds** for all 384 trajectories. The main independent verification charged **374.217403 seconds**; the locked analysis charged **39.794466 seconds**. Figure generation charged **10.702480 seconds**, including a writable font-cache build. Full CPU usage, including design, all checks and publication audits, is recorded in the final package audit and ledger.

G/A-GEM averages 5.312 seconds per complete trajectory versus H's 2.638, about **2.01×**. Prediction plus learning timers average **1.481 seconds for G versus .937 seconds for H**, about **1.58×**, excluding separately timed assessment. G's observer alone averages 3.073 seconds. Thus the full-pipeline ratio is not an isolated learner-latency estimate; both measurements show additional work in this implementation.

The diagnostic `gate_gradient_outer_products` has the selected-contribution interpretation explained above. Dense products and final ID ordering are explicitly counted separately in the exported resources; the gate has not been represented as free computation.


Total charged before the final packaging audit: **1,713.265965 CPU seconds**, including the original design/routine allowance. The [closing resource record](verification/resource_final.json) adds the measured packaging audit and gives the exact final total. The 7,200-second ceiling was retained throughout. Git transfer and prose-editing wall time are not reported as neural compute.
