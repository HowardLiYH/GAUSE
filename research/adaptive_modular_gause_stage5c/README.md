# Adaptive Modular GAUSE Stage 5C — completed

**Flexible learning allocation improves prediction in the versioned calibration context, but does not pass the retained-knowledge requirement.** Nonempty matching improves paired causal prediction by 14.63% with SGD and 19.49% with A-GEM, in all twelve environments per rule. Retention fails in ten and eight environments, principally at A1 recurrence. The original benchmark shows no reliable prediction benefit. No relaxed policy passes the joint criterion.

Read the [final report](REPORT.md), [recommendation](RECOMMENDATION.md), [mathematical specification](MATHEMATICS.md), [design review](DESIGN_REVIEW.md), [locked protocol](PROTOCOL.md), [resource account](RESOURCES.md) and [reproduction instructions](REPRODUCE.md). The [user directive](USER_STAGE5C_DIRECTIVE.md) is preserved verbatim, alongside the [previous root README](archive/README-at-5aa2a58.md).

- [x] Review the feasible-set-only intervention and its limitations.
- [x] Derive map counts, inclusion, same-state monotonicity, unrestricted decomposition and switching threshold; provide useful-imbalance and starvation counterexamples.
- [x] Audit seeds and select fresh original environments by true metadata strata; select independent calibration environments without performance inspection.
- [x] Lock each benchmark's actual settings and preserve the A0/A1 version contract.
- [x] Implement 6/14/16-map policies in an isolated directory without modifying historical learners.
- [x] Pass 14 tests and six exact full-trajectory balanced baseline comparisons.
- [x] Verify 18 preflight and twelve reporting checkpoint continuations, causal serving, replay/protection, evidence isolation and one commit per round.
- [x] Profile on old seeds and pass the 7,200 CPU-second resource gate before reporting.
- [x] Complete all 432 reporting trajectories and 432,000 committed updates with no discarded run or tuning.
- [x] Report twelve primary and six secondary environment-level paired comparisons, intervals, multiplicity and 2,304 retention checks.
- [x] Preserve ownership, utilization, acquisition, recovery, protection, projection and version-specific diagnostics.
- [x] Independently recompute result statistics, full common-prefix states and versioned endpoints; verify all prior files are preserved.
- [x] Update the public README and archive its previous version.
- [x] Record the failed joint gate, retain positive calibration findings and conclude Stage 5C.
- [ ] Implement a new protection or compositional architecture — not started; requires a separately authorized design.
- [ ] Resume M4 sweeps, transfer, migration, expansion or control experiments — not started.

Balanced matching remains the working reference. Nonempty matching is retained as an experimental comparator, not a validated retention-safe replacement. The recommendation is a future **design review of selective knowledge protection before compositional implementation**, without initiating either here.

The [machine-readable analysis](analysis/analysis_summary.json), [primary/secondary comparisons](analysis/comparisons.json), [verification](verification/final_checks.json), [additional raw-boundary audit](verification/extra_checks.json) and [source lock](configs/source_lock.json) support the conclusions. [Reproduction](REPRODUCE.md) explains which sources were locked before reporting and which additional audits/presentation scripts were added afterward.

The [final tie-case correction](TIE_CORRECTION.md) qualifies the switching-threshold statement and records the extra regression test. Experimental enumeration and reporting results are unchanged.
