# Fixed resources and conditional execution gate

**Proposed resources, not measured candidate runtime.** No Stage 7B router/model has been implemented or trained. The authorized diagnosis cost is recorded separately in [the ledger](results/resource_ledger.jsonl); it remains part of the same 7,200-CPU-second ceiling for a possible later approved experiment.

## Exact model and evidence payload

A–F retain 448 float64 expert parameters (3,584 bytes). H has 392 (3,136 bytes). G has 392 expert plus 52 gate parameters, 444 float64 values (3,552 bytes). All obey the 448-parameter ceiling; none receives free gate, extra head or optimizer state. SGD/A-GEM add no momentum array. Equal ceiling is not exact total/expert/active-capacity matching; the [protocol table](PROTOCOL.md) states each comparison's match.

The shared evidence/manager allocation remains **14,336 bytes**:

| Block | Offset | Bytes | Preserved capacity |
|---|---:|---:|---|
| Replay | 0 | 3,920 | 5×7 records |
| Discovery | 3,920 | 4,480 | 5×8 records |
| Audit | 8,400 | 4,480 | 5×8 records |
| Capability metadata | 12,880 | 960 | 5×192 bytes |
| Global metadata | 13,840 | 496 | one packed record |

Each observation remains 112 bytes (twelve float64 inputs, one float64 target, one uint64 ID); all **115 slots** survive. Only previously reserved bytes receive new semantics. All arms use the extension and keep the same allocation, so recording historical routes does not silently enlarge G's memory.

Within each capability record, offsets **177–183** store seven uint8 replay route IDs; offsets **184–191** store two float32 probabilities for physical slots 0 and 1. Global offsets **386–485** store the other 25 probabilities, flattened in capability-major order for slots 2–6. Global offsets **486–495** remain ten zero bytes. Total used extension: `5×7 + 35×4 = 175` of the prior 185 reserved bytes. All preexisting nonreserved fields and offsets remain intact. [Complete proposed packed layout](configs/memory_layout.json).

Metadata probability is for the lower-ID selected member; the other probability is one minus it. It is a diagnostic record, never the current learned gate or a training target. No old model/router snapshots are learner memory. Schema version becomes 2. New validation must explicitly permit the extension and G's global router-dependency bit. This proposal is not implemented by editing the historical Stage 7A dtype.

Additional gate/dispatch **work counters** are per-step trace outputs aggregated by the observer, not undeclared persistent learner caches. The existing 24 manager work counters retain their allocation. Observer checkpoint state, logs and arrays are separately counted. Inactive model reserve cannot be converted into extra observations, optimizer moments or an undeclared parameter bank.

## Actual work and temporary memory

For each G input, all four gate rows are scored: 48 multiplications and 48 additions including biases for the affine logits, plus ranking, selected softmax and composition. Count actual comparisons/softmax calls and operations rather than claiming those affine operations are the whole gate cost. Two width-7 experts are active per prediction. Across sixteen examples their union can include all four experts; current and reference gradients can involve up to 444 permitted coordinates. Router backpropagation and historical route rescoring count.

Record gate forward rows, logit evaluations, selected-set softmax calls, example-module dispatches, route groups, current/replay expert forward/backward unit-examples, router gradient contributions, complete-path quality losses, audit/discovery work, projection work and actual changed blocks. Include all-route observer/scoring computations. Cache reuse is allowed only when its actual allocation and avoided work are counted; never call a dense all-expert forward sparse merely because two outputs are selected afterward.

Use grouped or streamed gradients instead of an N×parameter Jacobian cache. Count input packets, selected IDs/probabilities, activations, gathered replay rows, compact gradients/directions, block masks and any copy-on-update geometry buffers. The same **65,536-byte explicit temporary-array ceiling** applies to all arms. Require measured allocation-tracing checks with NumPy visibility, separate assessment and initialization checks, and process RSS for Python/native-library workspace. A paper estimate below the ceiling is not a pass.

The runner records learner, quality-scoring and observer timing categories, full-pipeline CPU, wall time, and artifact sizes. Avoid adding overlapping timer categories twice. Process high-water RSS across a shared process is cumulative and cannot be compared as isolated per-arm RAM. Sparse prediction is not equal or reduced total learning computation.

## CPU-first plan and mandatory gate

Use one worker; set BLAS/OMP/Accelerate/NumExpr thread-limit variables to one and record versions and available runtime thread introspection. No GPU, cloud account, real robot or external dataset is required for this proposed small supervised study.

A conservative planning assumption is twice Stage 7A's largest observed reporting trajectory, `2×3.327377 = 6.654754` CPU seconds per new full trajectory. This is **not a measured router runtime**. With 193.953552 seconds charged for current design/diagnosis/verification, a 600-second implementation/preflight provision and 1,200-second analysis reserve, the planning total is about `193.953552 + 600 + 1200 + 2×384×6.654754 = 7,104.80` seconds. The margin is narrow. A slower implementation or more expensive verification can fail the gate; the study must then stop for review.

After separate implementation approval, replace the provision by actual charges and measure all sixteen complete preflight configurations, including every required diagnostic, checkpoint and serialized artifact. Reporting is allowed only if

$$C_{\rm already\ charged}+2\times384\times c_{\rm slowest\ full\ preflight}+1200\le7200.$$

Use the same charged ledger from this design task. Count failed attempts, numerical checks and analysis. Before every reporting run ensure the live total still protects the 1,200-second analysis reserve; apply an OS CPU limit to scientific subprocesses. Stop on a gate failure or impending ceiling and preserve incomplete artifacts. Do not reduce the matrix, probe count, endpoint set or diagnostics to force completion.

Publication/reading wall time is not claimed as neural CPU. A 180-second conservative design/routine allowance is charged; local scientific subprocess user-plus-system CPU is measured separately. The ledger and final design audit give the current exact total. All candidate training/preflight numbers remain future requirements until separately approved and measured.

## Completed design-stage consumption

Total charged so far: **193.953552 CPU seconds**, including 180 seconds of design/routine allowance. The fixed diagnosis charged 10.421377 seconds, summarization/figure generation .607614 seconds, and independent saved-state/static verification 2.924561 seconds. All scientific subprocesses exited successfully. The seed-exclusion audit rejected previously listed IDs without generating environments or reading candidate performance. No candidate training or empirical router preflight ran.
