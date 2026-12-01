# Stage 9A — Final Feature-Reproducibility Resolution

I have reviewed the split-amendment and feature-parity report at commit `5d1230059863cbf3b32fd1079178a790074b091e`.

The stopping decision was correct. Preserve all original parity measurements and the failed gate.

Our primary research objective is independent validation of modular continual learning, not indefinite reconstruction of historical image preprocessing.

I approve the following bounded resolution procedure.

## 1. Preserve the completed data contract

Retain:

- All 32,983 eligible training images.
- All 5,500 primary test images.
- The frozen development/reporting partitions.
- The recurrence halves and schedule.
- All secondary evaluation groups.
- The exact duplicate exclusions.
- The released bucket-0 MoCo encoder checkpoint.

No new split, benchmark, encoder or architecture is authorized.

## 2. Conduct one bounded parity diagnosis

Investigate why 27 images reproduce their released features almost exactly while five exhibit substantial mismatches.

Prioritize:

- Original image dimensions and aspect ratios.
- Resize dimension calculation.
- Center-crop rounding and pixel offsets.
- Historical torchvision/Pillow implementation differences.
- JPEG decoding and color conversion.
- EXIF orientation.
- Image-to-feature ID association.
- Possible historical changes to the image files.

Compare passing and failing images rather than inspecting failures alone.

Use only the existing development images. No official test images or model-performance outcomes may guide preprocessing selection.

Allow at most 300 CPU seconds of additional diagnostic work, charged to the existing cumulative ledger.

Do not conduct an unrestricted preprocessing search.

## 3. Historical reproduction path

If a documented, credible historical preprocessing difference explains the mismatch, freeze the corrected extraction recipe.

Require all 32 original development images to satisfy both existing numerical tolerances.

Also verify the locked recipe on 64 additional prospectively selected development images, disjoint from the original diagnostic sample.

Freeze these additional IDs before diagnosis and do not inspect their feature discrepancies until the proposed recipe is fixed.

Retain:

- Relative L2 error tolerance of 1e-4.
- Maximum coordinate error tolerance of 5e-4.

Do not relax either tolerance.

If the corrected recipe passes all checks, retain the released training features and generate only the missing test features under the previously approved resource gate.

## 4. Definitive fallback: consistent full feature regeneration

If the bounded diagnosis cannot establish historical reproduction, conclude the historical-parity branch.

I authorize a fallback that regenerates features for both training and test images using the same released frozen MoCo checkpoint and the original pinned CPU extraction implementation from the stopped parity experiment.

Use the identical label-independent preprocessing for every image.

Do not mix historical released feature tensors with newly generated tensors in the primary learner experiment.

Do not alter the encoder weights, train a new encoder or fit preprocessing statistics.

Preserve the original released features and their hashes.

Validate deterministic extraction, image-to-vector correspondence, shape, dtype, finiteness, repeatability and checkpoint identity.

The historical parity failure remains recorded. This fallback replaces the historical-feature reproduction requirement with a common-feature-generation contract; it does not reclassify the failed parity test as a pass.

Describe the resulting benchmark accurately as a minimally deduplicated CLEAR-based recurrence adaptation using consistently regenerated features from the released frozen MoCo encoder.

## 5. Resource amendment

For the full-regeneration fallback, increase the combined feature-diagnosis, parity and extraction sub-cap to 6,000 CPU seconds.

Retain the overall cumulative 28,800 CPU-second Stage 9A ceiling and 3,600-second analysis reserve.

Before full regeneration, measure the complete extraction pipeline on development images and apply a conservative factor of two to the projected cost for all 38,483 eligible images.

Include prior parity work, diagnostics, validation and artifact storage operations in the accounting.

Proceed only if the measured projection fits the amended sub-cap and preserves the remaining study requirements.

Retain the 2 GiB process limit, CPU-only workflow and all learner-memory constraints.

Do not reset the CPU ledger.

## 6. Resume independent validation

Once either the historical reproduction path or the consistent-regeneration path passes its respective verification gates, proceed with the existing approved Stage 9A experiment.

Retain:

- Seventeen configurations.
- 204 development trajectories.
- Seventeen complete computational preflights.
- 408 reporting trajectories.
- Sixteen primary statistical tests.
- All 3,840 retention guards.
- All external baseline-fidelity requirements.

Freeze the actual feature representation before learner development and use it identically across all configurations.

Recalculate the empirical resource gate using the remaining cumulative budget.

Do not initiate additional preprocessing variants after learner outcomes become available.

If a material verification or resource gate fails, stop and report the issue. Otherwise, complete Stage 9A, publish the full results and stop for manuscript review.

Do not reopen historical GAUSE architecture development.

Our priority is obtaining independent scientific evidence, not indefinitely refining data-preparation procedures.