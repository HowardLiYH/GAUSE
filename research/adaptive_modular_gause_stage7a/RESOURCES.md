# Common memory and measured-work contract

Design estimates only. No modular runtime, initialization sample or neural trajectory was measured for this proposal. The prospective CPU gate remains mandatory after approval.

## Persistent numerical state

All architectures store **448 float64 expert parameters = 3,584 bytes**, zero learned router/head parameters and zero momentum/Adam state. The monolith gain is a fixed schema constant. Module widths, route masks and configuration identity are included in the manager layout. A global initialization seed plus clock generates the existing stateless random tapes; no uncounted persistent RNG state is needed.

The old [state layout](../adaptive_modular_gause_stage5a/state.py) has five 256-byte records and a 176-byte global record. Named reserved bytes total **5×16+56=136**; explicit padding adds 30, giving 166 reclaimable bytes. Increasing five EMA rows from two to six float64 entries alone costs **160 additional bytes**. Four rather than two module revision/commit counters cost another 16, before historical-route masks and local learning-route state. Reserved/padding fields alone are insufficient.

Propose the following **common repack for every arm**, preserving the full evidence allowance:

| Block | Offset | Bytes | Contents |
|---|---:|---:|---|
| Replay | 0 | 3,920 | 5 capabilities × 7 observations × 112 bytes |
| Discovery | 3,920 | 4,480 | 5 × 8 × 112 |
| Audit | 8,400 | 4,480 | 5 × 8 × 112 |
| Capability metadata | 12,880 | 960 | 5 × 192 |
| Global manager | 13,840 | 496 | One packed record |
| **Evidence/manager total** | | **14,336** | All 115 observations retained |

An observation contains twelve float64 inputs, one float64 target and a uint64 provenance ID: 96+8+8=112 bytes. [Exact field types, counts and offsets](configs/memory_layout.json) are normative, little-endian and unaligned. All arms allocate six EMA slots per capability, four module counters and six route masks; unused slots remain initialized and inaccessible to selection. Model plus manager payload is **17,920 bytes**. There are 185 reserved bytes after repacking; they remain unused in v1.

The new metadata preserves observation counts/positions, version keys, EMA/count/time, audit consumption/refresh counters, zero-reference accumulation, finalized historical route/time/mask, current-version pointers, ownership, per-version last-learning route, final-50 history, clock/seed and counters. Initial historical and last-learning routes are −1; historical dependency masks are 0; static route masks come from the architecture table; history is −1; EMA valid entries are 1.01; counts are 0. Initialize model revisions at 0, previous capability at −1, clock/history count at 0, parent pointers [0,1,2,3] with neutral unseen rows, B/E ownership [0,1,0,1], other unused ownership to −1. Settings store learning rate, switch penalty, EMA new weight and clip norm. Reserved/unused bytes are zero. Configuration ID and schema version identify immutable constants such as threshold .5 and maximum assessment age 300.

To make space, remove persistent **unused functional-assessment caches**: mean/variance/status, cached assessed model/evidence revision, EMA model-revision snapshots and audit-mean copies. These did not drive the preserved learner's allocation or gradients. Old assessment artifacts remain intact. They are not new free learner state elsewhere. Additional explanatory assessment summaries may be derived from trace/checkpoint copies in an isolated offline observer, counted in CPU/RSS/disk, with no path back to the learner.

Keep the old online buffer-consumption behavior: every ten completed updates compute discovery sample mean and unbiased variance for each complete route; use SE=√(variance/n). A candidate requires 64 accumulated scoring targets, eight discovery examples, observation age ≤300 and at least one route satisfying mean+2SE ≤ .5·zero-reference or mean−2SE > .5·zero-reference. Query/consume a full, unconsumed, age≤300 audit block only for such a candidate; record its predictions and counters, without retaining result caches. Computing discovery moments at that same instant obviates cached revision freshness tests. Preserve old first-fill audit and FIFO replay/discovery insertion semantics. The five-offset cached observer is omitted from online execution because it was read-only; it can be reconstructed offline if needed and charged. No M4 decision is introduced.

This must be proven equivalent for B/E on every buffer ID, consumption event, EMA, ownership, historical recipient, sampled replay sequence and parameter update. It is a semantic/numerical baseline-parity requirement, **not** byte identity of differently packed checkpoints. If the cache removal unexpectedly affects learning, stop and correct the repack before reporting; do not relax baseline parity.

## Temporary arrays and process overhead

Set a common maximum of **65,536 bytes for explicitly allocated live learner scratch arrays** (excluding persistent model/manager). This is a proposed engineering gate, not an already measured implementation fact. Use views into a bounded arena or demonstrate an equivalent peak-live allocation inventory. A feasible conservative inventory includes:

| Learner temporary allocation | Maximum bytes |
|---|---:|
| Current + quality packet, 32×13 float64 | 3,328 |
| Copied replay rows, 16×112 | 1,792 |
| Four full 448-entry float64 gradient/direction/work vectors | 14,336 |
| Current preactivation/hidden/derivative/delta, 4×16×32 float64 | 16,384 |
| Separate historical preactivation/hidden, 2×16×32 float64 | 8,192 |
| Module-output caches, at most 32×4 float64 | 1,024 |
| Complete-path predictions, 16×6 float64 | 768 |
| Residual vector | 128 |
| Route/example losses, 8×6 float64 | 384 |
| Matching map objective scratch, 14×4 float64 | 448 |
| Sampling priorities, indices and bounded bookkeeping scratch | 4,096 |
| **Inventory subtotal** | **50,880** |
| Remaining allocation margin | 14,656 |

Reuse buffers serially; never materialize an uncounted full gradient per historical path per observation. Include copies created by packing, masking, fancy indexing, concatenation and normalization in the audited peak. Old parameters/checkpoint copies used by scientific observers are **research-only extra storage**, reported separately; they must not be available to a future learning step. Library/BLAS scratch, Python objects, allocator fragmentation and process baseline do not disappear into this numerical arena: record process peak RSS, runtime/library versions and an object/array inventory too. Equal numerical payload is not a claim of equal RSS.

Stream fixed evaluator probes in blocks of at most 128 when doing module ablations. Report evaluator input/target storage, read-only parameter copies, gradients, temporary predictions and trace/checkpoint disk bytes separately. No model-sized persistent teacher or per-task neural checkpoint is available for learning. Checkpoint files are reproduction artifacts, not extra memory that the algorithm may read.

## Work counters

The 24 uint64 learner counters are listed in [memory_layout.json](configs/memory_layout.json). A **forward-unit example** is one input processed by one hidden unit; a backward-unit example is one such unit's parameter-gradient contribution. Keep actual forward/backward invocation counts where specified, current/history/quality/assessment/audit categories, selected replay examples, composition additions, objective evaluations, EMA entries, projections/conflicts, clipping and joint commits. Module opportunity counts are separate uint64[4]. Additional detailed event logs are write-only research artifacts and count toward process resources.

A forward/backward call is one actual module-kernel invocation on one batch; a fused kernel records its explicit constituent-module count. An example counter counts observation rows, whereas a path-example counter counts rows times evaluated complete routes. `history_examples` counts the ordered selected replay rows once, not once per overlapping module. Composition additions count rows times (path length−1) on each actual composition, including repeated computation; evaluator-only operations belong to the separate observer ledger. Objective evaluations count one map cost in B/E or one path cost in C/D/F; prefix bypasses count zero. EMA updates count valid route entries. A projection call means invocation with a nonempty historical gradient vector, including zero/nonconflicting vectors; conflicts count the negative-dot branch. Clipping counts commits with preclip norm>10. Current training all-route trace forwards are charged to `current_forward_units`, while serving-only forwards are charged to `serving_forward_units`; if shared, charge actual work once and log the cache reuse. No counter credit is earned for hypothetical avoided work.

Count actual work, including redundant computations retained for baseline parity. A module evaluated once may supply several route outputs, but every route composition and loss is still charged. For a width-h forward on n inputs, report **13nh dense multiply-accumulate contributions** (12nh input projection plus nh output combination), nh bias additions and nh tanh evaluations; do not label this an exact hardware FLOP count. Backpropagation adds parameter reductions and elementwise derivatives; count the actual operations/array shapes, not a fictitious one-gradient-per-optimizer-call constant. Report these structural counters alongside measured CPU and RSS.

| Work axis | A | B/E/F | C | D |
|---|---:|---:|---:|---:|
| Stored hidden width | 32 | 32 | 32 | 32 |
| One served path width | 32 | 16 | 16 | 16 |
| Current update width | 32 | 16 | 16 | 16 |
| All-module scoring width | 32 | 32 | 32 | 32 |
| Scored paths per quality example | 1 | 2 | 6 | 3 |
| Pair additions per quality example | 0 | 0 | 6 | 3 |
| Maximum replay observations | 16 | 16 | 16 | 16 |

For the eight scoring examples, all-module forward work is 256 unit-examples in every arm, but C adds 48 and D 24 pair additions, plus six or three sets of losses. A's fixed scale is also counted. Training-path backward work is 512 unit-examples per current batch for A versus 256 for sparse arms. An old composed route may require forwarding a frozen partner; historical backward work counts only overlapping active blocks. Report scoring-inclusive and observer-inclusive costs separately from hypothetical serving-only sparse inference. B/E's map enumeration and C/D/F's local route objectives also differ.

## CPU planning and eventual gate

The maximum measured Stage 6B trajectory CPU among all 150 preflight/reporting runs was **2.410252 seconds**, from `calibration_e91016_i92001_versioned_nonempty_gem/summary.json`. This is a historical reference, not a measured Stage 7A estimate. Propose a conservative planning assumption of three times that maximum: 7.230756 seconds per modular trajectory, including the future diagnostic workload. Apply another factor of two for the resource gate:

$$
180+600+1200+2\times288\times(3\times2.410252)
=6144.915456\text{ CPU seconds}<7200.
$$

The 180-second design/routine allowance is a charge, not a fabricated runtime measurement. The 600-second implementation/preflight allowance is a planning provision; replace it by measured charged cost at the empirical gate. Log all invoked test/training/analysis subprocess CPU, including failed attempts, and include any routine/design work exceeding its allowance. Literature reading wall time and remote web service compute are not local experimental CPU. No GPU/cloud/robot data is needed for this proposed small CPU study.

After approval, require actual charged costs plus **2×288×slowest complete twelve-arm preflight CPU +1,200 analysis/verification reserve ≤7,200**. Time the same complete trajectory function, including checkpointing and stipulated observers, with process user+system CPU; include child-process CPU if any (one worker is prescribed). Measure wall time and peak RSS as well. Set numerical thread environment variables to 1. No reporting run starts if the gate fails. Stop before the ceiling if running costs threaten the reserve; preserve all incomplete artifacts. No silent diagnostic reduction or matrix thinning is allowed to force a pass.
