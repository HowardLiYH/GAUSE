# Verification and provenance

**115 tests passed in 15.98 seconds:** the previous 102 tests plus 13 follow-up cases. See [the saved test output](results/tests_final.txt) and [new test source](tests/test_assignment.py). No historical test or implementation was edited.

The new checks cover metadata-only balanced seed selection; dominant-window ties and unbalanced map preservation; exact continuous continuation against the unchanged neural implementation; preservation of the common acquisition prefix; fixed recipients with continuing model/EMA/EG learning; exact continuation and frozen checkpoint resume; learner-array permutation invariance; diagnostic/evaluation noninterference; and served/best/gap decomposition. The profiling stage additionally verified byte-identical full-size branch starts and all 400 prefix rounds in its four parent pairs.

## Final artifact checks

The [read-only verifier](verify.py) checks source and protocol locks, archived source hashes, the reporting-start lock, all run/raw-file hashes, all recomputed raw metrics, causal served losses, finite traces, normalized affinity rows, update/parameter/state budgets and frozen recipient choices.

The completed run verifies:

- 120 unique reporting trajectories and **6,480 evaluation events**.
- **48 byte-identical continuous/frozen starting-checkpoint pairs**.
- **24 identical pre-change condition-prefix pairs**, verifying unchanged/changed pairing before the intervention.
- **24 exactly identical matching/frozen-matching complete traces and evaluation histories**, including checkpoint model parameters. This is an outcome check of these specific runs, not a universal algorithm property.
- All **1,654 files** in prior commit `9d35cae052317b9a30045bc3e24a3b2b5632c516` unchanged, including historical implementations, neural/linear results and prior indexes/manifests.
- 448 parameters and 900 updates for every conceptual trajectory, with each numeric-state budget at most 4,000 bytes including a conservative extra frozen-map copy.

The [final verification record](results/verification_final.json) and [analysis validation](results/reporting/validation.json) contain these checks. The directory's [delivery manifest](DELIVERY_MANIFEST.json) hashes all new deliverables except itself; caches and bytecode are excluded. The old research delivery manifest is intentionally preserved rather than overwritten.

## Locks and analysis chronology

The protocol, generator dependencies, training implementation, selected settings and metadata-only environment selection were locked before profiling and reporting. The source fingerprint is `6de52ec57b7d192f58c8f1e6c86faf8e07679c930416e016cf3724acbe610303`. The inherited neural generator and learned hyperparameter choices were not retuned. No reporting outcomes changed the scientific execution code or criteria.

Analysis adds a clearly labeled post-hoc explanation of the first B decision using already saved scores/affinities. It requires no additional fitting and cannot change any gate. The analyzer also derives all-return zero-shot summaries from the stored events. Analysis/reporting code is covered by the delivery manifest separately from the pre-report execution lock. Statistical intervals remain the prespecified paired environment t intervals, with stratified bootstrap sensitivity intervals shown alongside them.

Unit tests and exact fork checks support the implementation's causal contrast. They do not prove that a six-environment result generalizes or that a cross-method comparison isolates only task maps. Between discovery methods, acquired weights and serving histories differ; within each continuous/frozen pair they start identical.

## Resources and resumption

The two-worker, one-numerical-thread-per-worker profile cost **8.891697 CPU-seconds**. Its fourfold conservative projection was **436.48 CPU-seconds**, below the approved 7,200-second ceiling. Reporting cost **99.650604 worker CPU-seconds**, for **108.542301** total experimental CPU-seconds. Reporting wall time was **51.760981 seconds**. Tests, analysis, parent overhead and publication are separate. Peak reporting-worker RSS was 80,838,656 bytes.

The shared-prefix execution used **88,800 actual reporting gradient updates** for **108,000 conceptual trajectory updates**. The two parent prefixes are physically executed once per five-arm cell; copied states provide the same 400-update learning history to both branches. Raw prefix/fork/tape records make this accounting auditable. Per-run tail/prefix/amortized timings and per-cell actual CPU are recorded separately.

Completed phases are reused without rewriting their timing manifest. Atomic block checkpoints support exact trajectory resumption. The parent dispatch ledger records conservative reservations before work starts, replacing them with measured CPU only when completion is recorded; interrupted attempts without measurements retain their reservation. The delivered runs have **zero unresolved reservations**. Fresh replay timings are not expected to match saved timings, and platform-dependent floating-point differences can affect near-tie choices.

All requested work for this stage is complete. No additional experiment has been started.
