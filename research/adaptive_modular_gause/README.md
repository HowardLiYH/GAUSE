# Adaptive Modular GAUSE — progress and reproduction

Status: **Stage 2 complete, verified and published to GitHub main.** Work stops at this boundary. No Stage 3 work is underway. The original investigation is preserved at `414b6dd330ba88cf34ea287bce260d07f66ba69c`. This is a new, bounded mechanism study, not a release or an established new algorithm.

## Results and primary documents

**[Read the complete Stage 2 report](REPORT.md).** Replay substantially improved several retention measures while increasing average online prediction error. A-GEM had smaller, often favorable effects. No planned comparison passed the complete locked success criterion; protected GAUSE did not establish a reliable overall advantage over protected matching. Completion of the study is not validation of the architecture.

- 288 reporting trajectories; 96 passing tests.
- Six independent environments, two paired initializations, two return conditions, 12 arms.
- All raw artifacts and the prior historical files verified; [independent arithmetic audit](results/verification/arithmetic_audit.json) passed.
- 330.947 charged CPU-seconds out of 7,200; no failed experiment or unresolved reservation.
- [Reproduction instructions](REPRODUCIBILITY.md), [final budget](BUDGET_SUMMARY.json), [delivery manifest](DELIVERY_MANIFEST.json), [figures](figures).

[Publication evidence and stopping record](PUBLICATION.md).

## Controlling instructions

[USER_RESEARCH_PLAN.md](USER_RESEARCH_PLAN.md) is the complete, verbatim user directive. SHA-256: `01152e21c09a387dadb980ba9ce57b2d26c99cfadf6eff54579c87ff973871b8`. The later instruction requires this README and the root README to track completion honestly.

## Stage 2 checklist

- [x] Save the complete directive verbatim.
- [x] Create isolated branch `codex/adaptive-modular-gause`.
- [x] Hash the prior tracked files and audit existing environment seeds ([preservation](configs/historical_files.json), [seed audit](configs/seed_audit.json)).
- [x] Archive the prior root README before updating its status ([archive](archive/README-at-414b6dd.md)).
- [x] Write architecture, literature, roadmap and mathematical specification.
- [x] Resolve design limitations and document the protection-set and statistical contracts.
- [x] Implement the 4 × 3 framework, causal replay memory, A-GEM and observers.
- [x] Pass mathematical, causal, baseline-equivalence, resource and reproducibility tests.
- [x] Complete a bounded development preflight; retain all attempts.
- [x] Pass the conservative 7,200 CPU-second budget projection.
- [x] Lock scientific sources, protocol, seed selection and decision criteria before reporting.
- [x] Execute all 288 reporting trajectories with at most two single-threaded workers.
- [x] Verify raw artifacts, counts, common prefixes, resource use and historical preservation.
- [x] Analyze paired environment effects, retention guards and factorial interactions.
- [x] Produce figures, extensive report and reproduction/delivery manifest.
- [x] Publish the verified completed package to GitHub main and record the commit.
- [x] Stop before Stage 3.

## Conditional roadmap — approval required

- [ ] Stage 3: assignment stability and protected learning allocation.
- [ ] Stage 4: population-aware retention protection and responsibility transfer.
- [ ] Stage 5: functional expert state.
- [ ] Stage 6: adaptation and specialist renewal.
- [ ] Stage 7: modern fixed-capacity modular architecture.
- [ ] Stage 8: M1/M6 integration.
- [ ] Stage 9: independent validation and theoretical development.

These unchecked roadmap boxes are conditional proposals, not commitments to execute. World models and control remain a possible downstream connection only.

## Documents and current evidence

[Architecture](ARCHITECTURE.md) · [Design review](DESIGN_REVIEW.md) · [Mathematics](MATHEMATICS.md) · [Literature](LITERATURE.md) · [Roadmap](ROADMAP.md) · [Protocol](PROTOCOL.md).

The current prereport suite passes **96 tests**, including inherited baseline regression tests. [Test status](results/verification/test_status.json) links to its exact output. [CPU ledger](results/budget_ledger.json) includes all measured test/experiment attempts and conservative reservations. The 72-trajectory development preflight passed, and the source/protocol/seed locks were written before reporting. The conservative total CPU projection was 1,236.03 seconds.

[Preflight checks](results/preflight/preflight_checks.json) · [Protocol lock](configs/protocol_lock.json) · [Source lock](configs/source_lock.json) · [Reporting seed selection](configs/reporting.json).

[Reporting manifest](results/reporting/manifest.json) · [Artifact verification](results/verification/reporting_verification.json). All 288 reporting trajectories passed verification.
