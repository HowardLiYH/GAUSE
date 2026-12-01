# Stage 9A — Split-Contract Amendment and Conditional Continuation

I have reviewed the completed split audit at commit `810df091ff8e967879feeec47507e11843a34584`.

The stopping decision was correct under the previous authorization.

I now approve the following narrowly scoped data-contract amendment.

## 1. Scientific interpretation

Our primary objective is context-aware continual learning across recurring temporal distributions, not generalization exclusively to unseen photographers.

Distinguish:

- Exact image duplication across training and testing.
- Distinct images contributed by the same photographer.
- Possible perceptual near-duplicates.
- Actual use of held-out test information during learning.

Photographer overlap is a disclosed dataset limitation, not an automatic reason to invalidate this study.

Do not claim photographer-disjoint evaluation.

## 2. Remove exact image contamination

Remove training image `5593352501` from the eligible training pool because it is byte-identical to official test image `5593445496`.

Preserve the original official test image.

Do not edit the downloaded source archives.

Implement the exclusion through a prospectively fixed derived-data manifest.

Additionally deduplicate the sixteen confirmed within-training byte-identical groups before development/reporting and recurrence-half assignment.

Use a deterministic rule that retains the earliest bucket and then the lowest image ID when labels agree. If an exact-content group has conflicting class labels, exclude that entire training group and document the reason.

Exclude every training record whose content matches an approved test image.

Publish the final eligible training counts by bucket and class, together with the exclusion rules and a reproducible audit.

No exclusions may depend on model predictions or performance.

## 3. Retain official test membership

Retain all 5,500 approved official test images in the primary evaluation.

Document the three within-test byte-identical groups.

Provide a secondary exact-content-deduplicated evaluation within each bucket/class, using a deterministic canonical image selection. Report any groups spanning different classes or buckets separately.

Do not replace the primary evaluation with the sensitivity analysis.

Do not include the 550 bucket-0 test images.

## 4. Relax the photographer-group requirement explicitly

Photographer-disjoint training and test membership is no longer mandatory for this research question.

Photographer overlap may also occur between development/reporting partitions and recurrence halves, provided exact image IDs and byte-identical contents remain disjoint.

Continue using deterministic class-stratified splits, with the previously specified proportions and hash-based assignments.

Audit and report source-group overlap across these partitions.

Photographer identities must not become model features, routing inputs, replay priorities or optimization variables.

Do not claim independence between photographs from the same source.

## 5. Photographer-overlap sensitivity analysis

Before model fitting, freeze a descriptive test partition distinguishing:

- Images from photographers represented in the original official training pool.
- Images from photographers absent from that pool.

Use the original training roster to make this classification fixed and conservative.

Report prediction and retained-capability outcomes on both subsets using the same trained models.

Publish subgroup counts by bucket and class.

Where a class-balanced subgroup metric is not definable because a class is absent, explicitly report that limitation rather than silently changing the denominator.

These are secondary descriptive analyses, not new primary hypothesis tests or replacement success criteria.

Do not train separate models for these groups.

## 6. Complete the amended intake

Verify that the derived training, development, reporting and test manifests satisfy the revised image-level separation requirements.

Preserve the original official-split failure and its evidence.

Describe the new dataset accurately as a minimally deduplicated CLEAR-based temporal recurrence adaptation.

Do not claim perceptual near-duplicate certification merely from byte hashes. Preserve the existing limitation concerning possible near-duplicates.

## 7. Resume the previously approved feature pipeline

Once the amended data gate passes:

- Freeze the 32 development-image parity sample.
- Perform the existing per-image numerical parity checks.
- Retain relative L2 tolerance 1e-4 and maximum absolute coordinate tolerance 5e-4.
- Retain the 2,400 CPU-second feature-extraction/parity sub-cap.
- Generate the 5,500 test features using the same released frozen MoCo encoder.
- Preserve all feature provenance and resource checks.

No preprocessing or encoder substitution is authorized.

## 8. Execute the original validation study conditionally

Retain the seventeen configurations, 204 development trajectories, seventeen complete ten-context preflights, 408 reporting trajectories, sixteen primary statistical tests and 3,840 retention guards.

Recalculate packet counts and resource estimates using the final deduplicated training manifest.

Keep the cumulative 28,800 CPU-second ceiling and all previously approved verification requirements.

Do not reset the CPU ledger.

Charge the secondary subgroup and deduplicated evaluation work within the existing budget.

If the amended data, parity, baseline fidelity and resource gates pass, proceed without another design-only review.

If a material gate fails, preserve the evidence and stop for review.

Do not initiate any new architecture development or historical mechanism optimization.

Complete Stage 9A once, publish all findings and stop.

Our priority remains obtaining independent evidence about modular continual learning.