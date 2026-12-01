# Stage 9A — stopped at the CLEAR data gate

**1 December 2026. No development training, reporting, model implementation or feature extraction was performed.** The conditional execution approval reached its explicit stopping condition: the approved release does not supply the expected frozen features for its official test set. This is a data-availability finding, **not an algorithm result**.

The [approval](USER_APPROVAL.md) requires a stop if expected frozen features are unavailable or incompatible. The [approved amendments](PROTOCOL_AMENDMENTS.md) are recorded, including linear ER, 408 reporting trajectories, 204 development trajectories, the sixteen-test family and 3,840 retention guards. Conditional reporting has not been activated.

## What was actually verified

The author-linked Hugging Face repository was pinned to dataset revision `b518a845a98f1c913497ab98a19727cb65b74e65`. HTTP range reads inspected the complete ZIP central directories. The smaller test archive was then downloaded outside Git and independently checked using Python's standard ZIP reader, all-member CRC checks and full SHA-256.

| Item | Result | Evidence |
|---|---|---|
| Training archive | 3,100,169,378 bytes; 33,382 ZIP entries; 110 `moco_b0` tensor files plus encoder/index structure | [Directory inventory](intake/clear10-train.zip.directory.json) |
| Official test archive | 179,932,729 bytes; 6,319 ZIP entries; **zero feature or tensor files** | [Independent confirmation](intake/confirmed_manifest.json) |
| Full test SHA-256 | `74c020cd8d59706527a6fa311c2f75727911c7430802cb0efe5ced5743e7e8bd`, matches publisher | [Published file](https://huggingface.co/datasets/elvishelvis6/CLEAR-Continual_Learning_Benchmark/blob/b518a845a98f1c913497ab98a19727cb65b74e65/clear10-test.zip) |
| Classes | Eleven, including background; train/test class-name files agree | [Confirmed manifest](intake/confirmed_manifest.json) |
| Training membership | 33,000 image IDs; 3,300 per bucket 1–10, 300 per class/bucket | Directory inventory |
| Test membership | 6,050 image IDs across buckets 0–10; **5,500 in approved buckets 1–10**, 50 per class/bucket | Directory inventory and metadata |
| Extra test bucket 0 | 550 images; outside the approved ten-bucket schedule, not added to evaluation | Confirmed manifest |
| Exact ID overlap | No duplicate image IDs within either split and no shared image IDs across train/test | Confirmed manifest; not a near-duplicate/source-group guarantee |
| One training feature dictionary | 300 entries, float32, shape `[2048]`; IDs match its training class and include none of that class's 50 official test IDs | [Metadata-only header inspection](intake/training_feature_header.json) |

The header inspection used a whitelist-only metadata reader. It did not load tensor storage values, import a learner, extract features or evaluate predictions. It verifies that one released dictionary is a compatible training feature file, **not** every training tensor or the missing test representation. The official test file's own history describes it as renamed from an image-only archive, corroborating its observed contents.

The publisher inventory contains no separate 2022 test-feature archive. The current author documentation and Avalanche archive definitions point to these same files. This establishes failure of the declared source-availability gate; it is not a claim that no compatible features could ever be obtained from the authors or another verified distribution. We did not substitute the 2021 release, resplit training data, switch encoders, omit test endpoints or generate missing features.

## What remains unverified

The intake is deliberately **partial and failed**, not a complete training-data certification. The full 3.1 GB training archive was not downloaded/hashed; its manifest distinguishes the publisher's expected LFS hash from a locally verified hash. Only one tensor dictionary's metadata was inspected. Full dimensions/dtype/finiteness, feature-ID coverage, encoder checkpoint hash/training provenance, cross-split source-group/near-duplicate checks, and development/recurrence split manifests remain pending.

Test metadata has source-user and image-hash fields, so a future source-group audit is possible; its availability must not be mistaken for verified separation. Author documentation describes bucket-0 self-supervised pretraining, but the serialized checkpoint/training history has not been independently audited. No learner normalization or other preprocessing was fit on any data.

Baseline implementations, gradients, replay behavior, checkpoint continuation and memory accounting have not passed verification. No learning rate was selected, no ten-context preflight ran, and the empirical CPU gate was not assessed. The anticipated independent scientific contribution therefore remains untested. [Preliminary source/licensing audit](SOURCE_AUDIT.md).

## Resources, publication and next decision

All intake subprocesses are charged in the [resource ledger](results/resource_ledger.jsonl), including a declared 180-CPU-second routine-work allowance. The data gate stopped the study long before the 28,800-second ceiling. [Resources and verification](VERIFICATION.md) distinguish CPU from download wall time and the future resource projection from actual work. No cloud/GPU resources were used.

This package publishes the approval, amended contract, exact intake inventories/manifests, checking source, baseline audit notes and gate result. The raw test ZIP stays outside Git; no images, tensor values, encoder weights or personal metadata values are redistributed. All previous GAUSE evidence remains preserved and the previous root README is archived.

**Recommendation for review:** consider a narrowly scoped amendment permitting deterministic test-feature extraction with the **same released frozen bucket-0 checkpoint**, subject to provenance, preprocessing-parity and CPU/memory gates. This would supply missing inputs without changing the predictor study, but it was not covered by the present availability condition and has not been performed. [Concrete amendment proposal](FEATURE_AVAILABILITY_AMENDMENT.md). Obtaining an author-released compatible test-feature archive would be another way to satisfy the original contract; none has been verified here.

The broader provisional manuscript title is **“Modular Computation and Knowledge Retention: A Resource-Constrained Study of Continual Learning.”** C remains the principal experimental candidate, not a validated algorithm. Stage 9A currently adds a reproducible intake audit and protocol clarification; it supplies **no independent validation evidence** for any architecture. Work stops for review, with all historical branches still closed.
