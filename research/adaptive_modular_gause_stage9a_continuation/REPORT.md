# Stage 9A continuation — amended split passes, feature parity fails

**1 December 2026. Stop for review before test-feature extraction or model fitting.** The [split-contract amendment](USER_APPROVAL.md) was implemented and independently verified. The subsequent fixed 32-image development parity test failed for five images. The resource projection passed. This is a feature-reproducibility finding, not evidence that a continual-learning architecture succeeds or fails.

## Amended data contract completed

The original [official-split audit](../adaptive_modular_gause_stage9a_execution/REPORT.md) remains unchanged. Both source archive hashes still match the pinned release, and an independent verifier recomputed all relevant image-byte hashes. No archive or released training feature was modified.

The derived training manifest excludes image **5593352501**, whose bytes match retained official test image **5593445496**. It also excludes sixteen noncanonical records from the sixteen confirmed within-training byte-duplicate groups. All those groups have agreeing labels; none required the conflicting-label exclusion rule. Earliest bucket, then lowest numeric image ID determines the retained record. The result is **32,983 eligible training images**. [Exact exclusions](intake/training_exclusions.json) · [duplicate groups](intake/training_duplicate_groups.json) · [full bucket/class counts](intake/counts_by_bucket_class.json).

| Bucket | Original training | Eligible | Excluded |
|---|---:|---:|---:|
| 1 | 3,300 | 3,297 | 3 |
| 2 | 3,300 | 3,299 | 1 |
| 3 | 3,300 | 3,299 | 1 |
| 4 | 3,300 | 3,296 | 4 |
| 5 | 3,300 | 3,300 | 0 |
| 6 | 3,300 | 3,298 | 2 |
| 7 | 3,300 | 3,300 | 0 |
| 8 | 3,300 | 3,298 | 2 |
| 9 | 3,300 | 3,296 | 4 |
| 10 | 3,300 | 3,300 | 0 |
| **Total** | **33,000** | **32,983** | **17** |

Fixed class-stratified hashes reserve **1,320 development images** in buckets 1/2: 1,056 for fitting and 264 for held-out development evaluation. The remaining **31,663 images** form the reporting stream: 15,838 in a-halves and 15,825 in b-halves. These sets and all recurrence halves are disjoint by image ID and exact contents. The fixed schedule requires **1,993 minibatches per reporting trajectory**, retaining short batches. Its first episode has 1,320 images, so the first 32 batches fit within 1a. Every primary class/half/bucket cell remains nonempty for each of the twelve frozen order seeds. [Packet counts and permutation hashes](intake/reporting_packet_counts.json).

Photographer overlap is now disclosed rather than prohibited. Development and reporting share 496 source groups, involving 818 development and 3,826 reporting images; other partition and per-bucket half overlaps are recorded in [source_group_overlap.json](intake/source_group_overlap.json). Identities are used only for audits and secondary evaluator membership, not model inputs, routes, replay or optimization. The dataset is a **minimally deduplicated CLEAR-based temporal recurrence adaptation**. It is not photographer-disjoint evaluation, and byte matching does not certify absence of perceptual near-duplicates.

## Secondary evaluation partitions frozen, outcomes not measured

All **5,500 official test images** in buckets 1–10 remain primary. The 550 bucket-0 images are excluded. The within-bucket/class exact-content sensitivity contains **5,498** records: two duplicate pairs each lose one representative, while the third pair spans buckets 1 and 2 and remains in both cells. No group spans conflicting classes. [Three test duplicate groups](intake/test_duplicate_groups.json).

Using the **original** training photographer roster, 3,602 test images are source represented and 1,898 are source absent. Counts are frozen by bucket/class in [test_subgroup_counts.json](intake/test_subgroup_counts.json). The source-absent subset has no hockey images in bucket 10, so its eleven-class-balanced metric is explicitly **undefined** there. The denominator will not silently shrink. [Metric validity flags](intake/test_subgroup_metric_validity.json).

One within-test byte-duplicate pair in bucket 6's background class straddles the two source categories. Thus those categories are not guaranteed independent even at the content level; source membership is an audit attribute, not a uniqueness certificate. No separate subgroup model is trained. Secondary outcomes would reuse the same held-out snapshot predictions and retention endpoints; they add no primary test or replacement criterion. Because feature parity failed, **only membership/counts are available, not subgroup prediction or retention outcomes**.

## Prospective parity test and observed failure

The [32-image sample](intake/parity_sample.json) follows the approved selection: smallest `SHA256(stage9a-parity-v1/<image-id>)` in each of 22 development bucket/class cells, followed by the ten smallest remaining development hashes. It contains no reporting or test images. [Manifest lock](intake/manifest_lock.json) and [source lock](verification/parity_source_lock.json) were saved before inference; an independent audit verified selection and unchanged sources.

The released encoder hash remains `cdc21554ff053203152fb388bf7f42fb76062336a09131207b82485f06aec847`. Strict loading, CPU-only tensors, frozen weights, evaluation mode and `torch.no_grad()` were used. The exact previously pinned PIL RGB, bilinear Resize(224), CenterCrop(224), tensor scaling and ImageNet normalization pipeline was retained. No alternative preprocessing was attempted. [Pinned environment](intake/parity_environment.json) · [prior source/encoder provenance](../adaptive_modular_gause_stage9a_execution/PROVENANCE.md).

Each image was compared with its released training vector. Error arithmetic used float64 on the two float32 vectors. Required limits were relative L2 **≤0.0001** and maximum absolute coordinate error **≤0.0005**, with both required for every image.

| Failed image ID | Bucket / class | Relative L2 error | Maximum coordinate error |
|---|---|---:|---:|
| 481625340 | 1 / baseball | 0.09746808 | 0.01761930 |
| 462209775 | 1 / bus | 0.07590454 | 0.00860328 |
| 1456735696 | 1 / racing | 0.11710956 | 0.01354510 |
| 2597894198 | 2 / soccer | 0.04164814 | 0.01225194 |
| 2090192059 | 1 / camera | 0.07631823 | 0.01389823 |

**27/32 images pass both checks; five fail both.** Among the passing images, the largest relative L2 is approximately 8.29e-7 and the largest coordinate error is 1.79e-7. The failures range from **4.16% to 11.71% relative L2**, against the approved **0.01%** tolerance. They are substantial mismatches, not marginal threshold crossings. Their cause is **not established** by this test. Passing most images does not authorize averaging away the failures or relaxing a tolerance.

[All 32 per-image measurements](results/parity_errors.csv) · [full result with reference/output hashes and timing](results/parity.json) · [verification of decisions](verification/parity_result_checks.json). The verification recomputes decisions and gate arithmetic from saved measurements and checks frozen sources. It is not a second feature extraction. Full extracted vectors were transient; the preserved numerical evidence consists of per-image error values, vector hashes, fixed inputs/source and all batch timings. No raw image, feature array or encoder weights are published.

## Resource gate and stopping boundary

The fixed parity batches were 10, 10, 10 and 2 images. CPU timing includes ZIP reads, image hashing, decoding, transforms, stacking, inference and output copying. Dividing each batch's time by its actual size gives a worst measured **0.061069 CPU seconds/image**, including the cold first batch and short final batch. Weight/reference loading and imports were also charged to the parity ledger.

The conservative projection is:

`5.286965 charged parity CPU + 1 bookkeeping allowance + 2 × 0.061069 × 5500 = 678.045965 CPU seconds`.

This is below the 2,400-second sub-cap and preserves the cumulative ceiling/reserve. Peak measured RSS is **898.73 MiB**, below 2 GiB. The complete parity and gate calculation consumed about **5.31 CPU seconds**. [Gate record](verification/parity_gate.json) · [cumulative ledger](results/resource_ledger.jsonl). Every earlier ledger row is retained verbatim; no budget was reset. Final package accounting is in [resource_summary.json](results/resource_summary.json).

**The numerical failure controls the decision despite the passing extraction resource projection.** No test-feature extraction occurred, no learning rate was selected, no model was fit and no official-test model outcome was opened. The seventeen configurations, 204 development trajectories, seventeen full preflights, 408 reporting trajectories, sixteen tests and 3,840 guards remain intact and unexecuted. Baseline fidelity and the full learner CPU/memory gate remain pending independently.

The [current approval](USER_APPROVAL.md) explicitly requires stopping on a material parity failure. This package preserves that outcome and stops for review. Explaining the development-image feature mismatch would require separately reviewed follow-up; no encoder substitution, preprocessing search, repeated parity attempt, threshold change, benchmark change or architecture development is initiated. These findings neither validate nor disprove the modular continual-learning candidate.
