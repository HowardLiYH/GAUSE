# Resource accounting

Stage 4A is CPU-only offline analysis. No GPU, robot data, paid cloud service, new neural trajectory, committed parameter update or handover was used. Archived arrays, deterministic input reconstruction and pure forward/gradient calculations supply the evidence.

## Actual Stage 4A computation

The [machine-readable ledger](results/budget_ledger.json) is authoritative. The ceiling is **7,200 CPU-seconds**, not two hours of elapsed reading/writing time. Numerical jobs use one worker and set the numerical thread limits to one. Timed jobs reserve CPU before execution and use a CPU timer; completed or failed work is charged by measured process CPU. The test child is charged separately. A retained **120 CPU-second conservative allowance** covers small interactive inspections, hashing, delivery checks and document/figure assembly outside the measured jobs. It is not reclaimed. No paid resources were provisioned.

The delivered ledger charges approximately **182.6 CPU-seconds (3.04 CPU-minutes)** including that allowance. Job details:

| Work | CPU seconds, rounded |
|---|---:|
| Offline tests, parent plus child | .362 |
| Two saved-state preflights | .328 |
| Full Stage 2 scan | 10.123 |
| Full Stage 3 scan | 19.443 |
| Descriptive aggregation and four figures | 4.764 |
| Figure QA revision / repeated aggregation | 5.254 |
| Independent saved-state and provenance verification | 22.363 |
| Failed and successful findings rendering | .002 |
| Conservative interactive/delivery charge | 120.000 |

One findings-rendering attempt failed because a zero-count category was absent from JSON; its exception and CPU charge remain in the ledger. The renderer was corrected to interpret absent category counts as zero. No scientific scan, threshold, historical file or locked analysis definition changed. Matplotlib used a temporary cache because the default user cache was not writable; figure generation completed successfully. Visual QA then corrected an axis range that clipped a positive environment and separated overlapping count annotations. Original figures and plotting source are preserved in `archive/figures_attempt001/`; all scientific tables and aggregate JSON remained byte-identical, checked against `configs/aggregation_before_figure_revision.json`. The repeated aggregation/plotting cost is charged above.

The full scans record **61,512 gradient calls over 1,065,136 examples**, plus **2,184,192 causal assessment forward examples**. These are offline observers, not training updates. There are 5,760 fixed-state next-batch snapshots and two replay-capacity calculations per snapshot; obligation rows additionally repeat three thresholds and must not be counted as separate gradient work. Independent verification recomputed 1,392 evaluator matrices; its additional forward count is in [verification.json](results/verification.json). Preflight/test costs are retained as separate ledger entries. Literature network access and language-model work are not local CPU experimental training time.

## Offline memory sensitivities versus prospective storage

The historical algorithm stored four tasks ×32 training examples =128 examples. Each stored regression example has twelve float64 inputs, one float64 target and one int64 sample ID: **112 bytes**. Example storage therefore occupies **14,336 bytes**, excluding common engine state. Two width-16 experts have 448 float64 parameters, **3,584 bytes**; the common EMA, matching state, counters and numerical workspace must also be counted in a future implementation audit.

Offline assessment capacities 8/16/24 are hypothetical partitions of those 32 slots. Causal threshold sums/counts and responsibility metadata are real additional state; the Stage 4A diagnostics did not deploy that state into the historical learners. Their saved models still used 32 replay examples per label. Do not describe the offline results as performance measurements of a trained 16/16 system.

For the **conditional Stage 4B design**, reserve a fixed 768-byte packed ledger and reduce replay to 14 per task while holding assessment at 16. All five arms receive identical allocations:

| Persistent component | Bytes |
|---|---:|
| Four task-label replay FIFOs: 4×14×112 | 6,272 |
| Four distinct quality FIFOs: 4×16×112 | 7,168 |
| Responsibility/verification ledger | 768 |
| Total within historical example-memory allowance | **14,208** |
| Unused reserve under 14,336-byte allowance | **128** |

The proposed packed ledger supports up to five capability records (the fifth can record old/new-A uncertainty without pretending it has separate evidence):

| Ledger field | Shape/type | Bytes |
|---|---|---:|
| Responsibility Z | 2×5 uint8 | 10 |
| Status | 5 uint8 | 5 |
| Capability IDs and observed task labels | 2×5 int32 | 40 |
| Data, verification and transfer timestamps | 3×5 int64 | 120 |
| Frozen zero sums/counts | 5 float64 +5 uint64 | 80 |
| Last assessed expert losses | 2×5 float64 | 80 |
| Query counts | 5 uint64 | 40 |
| Consecutive pass counters | 5 uint32 | 20 |
| Model revisions | 2 uint64 | 16 |
| Evidence revisions | 5 uint64 | 40 |
| Prior incumbent IDs / transition record | 5 int64 | 40 |
| Assessment-size counters | 5 uint32 | 20 |
| Alignment and fixed scratch reserve | — | 137 |
| Total | — | **768** |

This is a proposed packed representation, not a claim about Python object overhead. A future implementation must measure actual persistent arrays and container overhead, allocate equal reserves to all arms, and count peak transient workspace separately. It must not introduce unbounded Python logs into the deployed memory allowance. Research logging/evaluator storage is separately audited and cannot feed policy decisions.

Five records do not solve five-capability data retention. The four FIFO/EMA columns still cannot verify or retrieve two unobserved versions of A. Storing separate version evidence would require repartitioning these same bytes and a causally observable version contract. That problem is explicitly unresolved; no hidden fifth buffer was added.

## Prospective compute cost

Assessment requires forward evaluations for both experts; learning-value and receiver-cost checks require extra gradients. Even with one committed parameter update, these operations are not free. The proposed Stage 4B schedule and 7,200 CPU-second dispatch budget appear in the [conditional protocol](STAGE4B_CONDITIONAL_PROTOCOL.md). No runtime claim for that implementation is established by the fast read-only Stage 4A scan, and no Stage 4B resource reservation or job has been started.
