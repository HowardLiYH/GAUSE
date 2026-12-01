# Stage 9A split amendment — stopped at feature parity

**1 December 2026. The amended image-level intake passed; numerical feature parity failed.** The approved deterministic exclusions leave 32,983 eligible training images and retain all 5,500 primary test images. Of the frozen 32 development images, 27 pass both feature tolerances and **five fail**. The extraction CPU projection passes, but that does not override numerical failure. No test features or learner results were generated.

[Report](REPORT.md) · [approval](USER_APPROVAL.md) · [data amendment](DATA_AMENDMENT.md) · [derived intake](intake/amended_intake.json) · [eligible counts](intake/counts_by_bucket_class.json) · [exclusions](intake/training_exclusions.json) · [independent intake verification](verification/amended_intake.json) · [frozen parity protocol](PARITY_PROTOCOL.md) · [all 32 measurements](results/parity_errors.csv) · [parity gate](verification/parity_gate.json) · [verification](VERIFICATION.md) · [reproduction](REPRODUCE.md) · [roadmap](ROADMAP.md).

## Completion checklist

- [x] Preserve the original official-split failure and archive the prior README.
- [x] Record the split-contract amendment and carry forward every previous CPU-ledger row.
- [x] Exclude all training content matching approved test images; deduplicate the sixteen within-training groups deterministically.
- [x] Publish eligible counts by bucket/class and the seventeen exclusions; preserve source archives.
- [x] Freeze deterministic development/reporting and recurrence halves; independently verify image/content separation.
- [x] Retain all 5,500 primary test images and record three within-test duplicate groups, including the cross-bucket group.
- [x] Freeze source-overlap and within-cell deduplicated sensitivity manifests, counts and missing-class flags.
- [x] Audit photographer overlap across partitions without using identities as learner inputs.
- [x] Recalculate 31,663 reporting-stream images and 1,993 minibatches per trajectory; verify primary prefix cells for all twelve order seeds.
- [x] Freeze the 32 development-only parity images, source hashes and unchanged numerical environment.
- [x] Execute the parity/profile study once and preserve all 32 measurements and batch timing.
- [x] Independently verify the saved gate arithmetic, source lock and ledger continuity without rerunning inference.
- [ ] Pass numerical feature parity — **failed: five images exceed both tolerances**.
- [ ] Generate 5,500 test feature vectors — **not authorized past the failed gate; not run**.
- [ ] Complete baseline fidelity, learner implementation and verification — **not reached**.
- [ ] Complete 204 development trajectories and seventeen complete ten-context preflights — **not run**.
- [ ] Complete 408 reporting trajectories, sixteen primary tests, 3,840 guards and secondary model-outcome analyses — **not run**.

The study stops for review under the [current approval](USER_APPROVAL.md). No encoder/preprocessing substitution, tolerance change, repeated parity attempt, test-image optimization or new architecture investigation occurred. C remains an unvalidated candidate.
