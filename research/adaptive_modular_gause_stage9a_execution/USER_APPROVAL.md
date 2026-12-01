# Stage 9A — Approval of Feature-Availability Amendment

I have reviewed the stopped-intake package at commit `cc59e19751ecd7be2208ed45bc34cb0741104018` and the proposed `FEATURE_AVAILABILITY_AMENDMENT.md`.

I approve the narrowly scoped feature-extraction remedy, subject to all specified verification and resource gates.

The missing test features constitute a data-availability issue, not a negative experimental result.

## Approved remedy

Generate the missing official test features using the exact released frozen bucket-0 MoCo encoder and the author's feature-extraction procedure.

Preserve the released training features, official train/test membership and existing CLEAR-10 release.

Use CPU-only execution, evaluation mode, strict checkpoint loading, no gradients and no learned preprocessing.

Pin the encoder hash, extraction source, image decoding, resize interpolation, antialiasing behavior, normalization and numerical-library versions.

Do not substitute another encoder or silently change the image transformation.

## Mandatory parity and intake gates

Complete all outstanding data, checkpoint, provenance, licensing, duplicate/source-group and split checks.

Perform the proposed 32-development-image parity test using the prospectively specified sample selection.

I approve the relative L2 tolerance of 1e-4 and maximum coordinate error tolerance of 5e-4.

Every selected image must pass. Do not merely average errors across images.

If parity fails, preserve the discrepancies and stop for review. Do not relax the tolerance or optimize preprocessing against official test images.

## Resource authorization

Approve the proposed 2,400 CPU-second extraction/parity sub-cap within the existing 28,800 CPU-second Stage 9A ceiling.

Retain the 3,600-second final-analysis reserve, 2 GiB process limit and all existing learner-resource requirements.

Profile the complete development-image extraction path, including image decoding, preprocessing and inference.

Proceed with full extraction only if the prescribed conservative resource gate passes.

Generate features for exactly the 5,500 approved test images. Keep bucket 0 excluded.

Test labels must not enter feature extraction, preprocessing selection, learning-rate selection or model fitting.

Keep the raw images, encoder weights and generated feature arrays outside Git. Publish reproducible extraction code, hashes, provenance and manifests.

## Resume the original study conditionally

Once the complete amended data gate passes, proceed under the previously approved Stage 9A protocol:

- All seventeen configurations.
- All 204 development trajectories.
- All seventeen ten-context computational preflights.
- All 408 reporting trajectories.
- Sixteen primary statistical tests.
- All 3,840 retention guards.

Retain every baseline-fidelity, memory, causality and CPU gate.

No further approval is required merely because the approved extraction remedy succeeds. However, any material data, parity, baseline-fidelity or resource failure requires stopping for review.

Describe the test features accurately as locally generated using the released frozen encoder, not publisher-provided test features.

Complete the independent-validation study once, if all gates pass, publish every outcome and stop.

Do not reopen architectural development or substitute another benchmark.

Our research priority remains independent validation of modular continual learning.
