# Stage 9A amended intake — split gate failure

**1 December 2026. Status: stop for review, before feature parity, extraction or model fitting.** The [approved remedy](USER_APPROVAL.md) resolves permission to generate missing test features. Its mandatory intake checks now identify a separate material incompatibility with the approved split contract. This is neither a failed parity test nor a negative architecture result.

## Verified finding and stopping decision

The original [proposal](../adaptive_modular_gause_stage8/INDEPENDENT_VALIDATION_PROPOSAL.md#data-intake-and-splits) requires verification of disjoint official IDs and available duplicate/photographer groups and a stop for leakage. The [conditional approval](../adaptive_modular_gause_stage9a/USER_APPROVAL.md) explicitly requires duplicate and source-group separation where metadata permits. The latest approval retains those checks and requires a stop for a material data failure.

The official membership has **zero shared image IDs**, but it is not content-disjoint or photographer-disjoint:

| Check, excluding test bucket 0 | Finding |
|---|---:|
| Official training images | 33,000 |
| Approved official test images | 5,500 |
| Shared image IDs | 0 |
| Shared byte-identical image contents | **1 pair** |
| Shared photographer IDs (`USER_ID`) | **1,713 groups** |
| Training images in shared photographer groups | 13,427 / 33,000 |
| Test images in shared photographer groups | 3,602 / 5,500 (65.49%) |
| Missing photographer IDs | 0 |

The duplicate is training image **5593352501** and test image **5593445496**, both bucket **6**, class **racing**. Their 34,076 bytes are directly equal, not merely perceptually similar or assigned the same hash. SHA-256: `48212c903c3767441ff31b824fa3f0f708cfce767fbc200521c21b13a789b47a`. [Exact pair](intake/exact_cross_split_duplicates.json) · [independent direct comparison](verification/independent_stop_checks.json).

The initial audit used metadata and SHA-256 image contents. A separate verifier independently traversed ZIP members, recomputed official IDs and raw photographer-ID sets, rehashed both full archives, and compared the duplicate's raw bytes. It reproduced every cross-split count without importing the audit implementation. Its `passed: true` means **verification of the stop succeeded**, not that the data passed.

The duplicate alone triggers the approved content-separation requirement. Photographer overlap independently fails the stated group-separation requirement. Sharing a photographer does **not** establish that every associated photo is a duplicate, that labels leaked into a learner, or that the published CLEAR benchmark is generally invalid. It does restrict a source-disjoint generalization interpretation. No model has been trained, so neither issue has a measured effect on Stage 9A scores.

Within the released training split there are sixteen two-image byte-duplicate groups; within approved test buckets there are three. The publisher's `HASH_VALUE` field has no cross-split overlap even for the verified byte-identical pair. Therefore that field and distinct Flickr IDs do not suffice to certify distinct image contents. No perceptual near-duplicate certification is claimed. [Complete audit](intake/data_audit.json).

## Checks that succeeded

Both archives match the pinned publisher revision `b518a845a98f1c913497ab98a19727cb65b74e65`. All 33,382 training ZIP entries and 6,319 test entries passed CRC checks; their central directories exactly match the earlier published inventories. Eleven class names agree. The 550 extra bucket-0 test images remain excluded.

- Training ZIP: 3,100,169,378 bytes; SHA-256 `125c35d3a4f5aa5bb9b7f63b3f61a137aec3e0f66b6768465c4eed110603fb4f`.
- Test ZIP: 179,932,729 bytes; SHA-256 `74c020cd8d59706527a6fa311c2f75727911c7430802cb0efe5ced5743e7e8bd`.
- All 110 released training feature dictionaries have exactly the expected 300 IDs, with finite float32 tensors of shape `[2048]`: **33,000 vectors checked**. None was replaced or regenerated. [Feature-file hashes](intake/released_feature_manifest.json).
- The released encoder loads strictly as ResNet-50 with identity final layer on CPU, with no missing/unexpected keys. All parameters are frozen and all modules in evaluation mode. It has **23,508,032 parameters**, 94,032,128 parameter bytes and 212,904 buffer bytes. Checkpoint SHA-256: `cdc21554ff053203152fb388bf7f42fb76062336a09131207b82485f06aec847`. [Checkpoint record](intake/encoder.json).
- The extraction source is pinned to author commit `620cab4a7d99921fde73b67b53879470533cb39a`. The adapter records PIL RGB decoding, bilinear short-edge resize to 224, antialiasing, center crop, tensor scaling and ImageNet normalization. Its source and installed dependencies are pinned; **numerical feature parity has not been established**. [Environment](intake/numerical_environment.json) · [provenance and licenses](PROVENANCE.md).

Bucket-0-only self-supervised pretraining is documented by the authors. Strict loading and hashes verify artifact identity/compatibility, not an independently reconstructed pretraining history. No future/test-dependent preprocessing was fit.

## Work deliberately not reached

The group-consistent development/recurrence split was not assigned after the material official-split failure. Consequently the 32 development-only parity IDs were not selected, no image forward pass occurred, and neither per-image parity nor extraction throughput was measured. The fixed tolerances remain **1e-4 relative L2** and **5e-4 maximum coordinate error**, with every image required to pass. No tolerance was relaxed.

No test feature arrays were generated. If approved in a future reviewed continuation, they would be **locally generated with the released frozen encoder**, not publisher-provided test features. Metadata labels were read only for intake membership, class counts and provenance; no extraction, tuning or learner consumed test labels.

Baseline fidelity, the complete learner resource contract, development, seventeen computational preflights, reporting and all statistical/retention tests remain unexecuted. Their prospective matrix and criteria are unchanged. This package makes no claim of independent validation or publication-ready algorithm superiority.

## Resources and preservation

All scientific commands and failures are in the cumulative [ledger](results/resource_ledger.jsonl), which carries forward 190.126136 CPU seconds from the prior intake and adds a conservative 180-second routine-work allowance. The verified work used about **540 CPU seconds cumulatively before final package verification**, well below the 28,800-second ceiling; the 3,600-second analysis reserve remains available. No parity/extraction CPU was spent, so the 2,400-second sub-cap was not the stopping cause. Peak measured process RSS was **787.5 MiB**, below 2 GiB. No GPU or cloud execution occurred.

Two implementation issues are recorded separately from the scientific stop. A sandbox denied process enumeration on the first monitor launch; no audit process remained, and 60 CPU seconds were conservatively charged. The monitor was then made to kill its child on monitoring failure. An initial checker incorrectly assumed every image had a `.jpg` extension; 248 training paths use other extensions. It was corrected to verify the released directory and image-ID stem while preserving the actual extension. The failed source and CPU charge are retained. Neither correction changed the data, protocol or tolerances.

Raw archives, weights and tensor values remain outside Git. Public artifacts contain checking code, hashes, image-ID/path manifests, aggregate licenses/group counts and the stop evidence. No photographer identities, nicknames, descriptions or geolocation values are published. Prior tracked evidence is checked against a saved SHA-256 manifest, with only the root README updated and its prior contents archived.

## Review boundary

**The current authorization cannot proceed past this split gate.** Preserving every official image and requiring exact-content and photographer-disjoint official splits cannot both be achieved on this release. A review must explicitly resolve the intended official-split versus source-disjoint interpretation and treatment of the exact duplicate before the approved parity/extraction pipeline could resume. No image deletion, regrouping, resplitting, benchmark substitution, budget increase or architecture development is performed here.
