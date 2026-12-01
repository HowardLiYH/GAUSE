# Stage 8 — consolidation package

**Completed 1 December 2026. No new training or architecture implementation.** This package consolidates evidence through Stage 7B at `33bab60d718979f0643581278595d54e62d3e1d6`, under the [saved user directive](USER_DIRECTIVE.md). It does not authorize another experiment.

Read the [consolidated report](REPORT.md) first. The recommendation is to frame an empirical mechanism study, retain C as an interpretable research candidate with strong whole-expert/monolithic controls, and review one independent real-data validation proposal. No validated superior algorithm or new mathematical result is claimed.

| Artifact | Purpose |
|---|---|
| [Complete evidence matrix](EVIDENCE_MATRIX.md), [CSV](EVIDENCE_MATRIX.csv), [JSON](EVIDENCE_MATRIX.json) | 21 stages/decisions, with hypotheses, mathematics, interventions, controls, positives, negatives, uncertainty, resources, limits and open questions |
| [Candidate selection](CANDIDATE_SELECTION.md) | A/B/E/F/C/H roles; separate SGD/A-GEM; preserve D/G without promotion |
| [Evidence-to-claim matrix](CLAIM_MATRIX.md) | Six scientific questions and the stronger claims the evidence cannot support |
| [Mathematical framework](MATHEMATICAL_FRAMEWORK.md) | Activation, update opportunity, overlap, gradient alignment and finite-step/routing limits |
| [Targeted prior art](PRIOR_ART.md) | Specific overlap with existing methods and theory, rather than an unbounded survey |
| [Publication assessment](PUBLICATION_ASSESSMENT.md) | Technical report, empirical study, algorithm and theory routes; candidate paper outline |
| [Independent-validation proposal](INDEPENDENT_VALIDATION_PROPOSAL.md), [design metadata](configs/validation_proposal.json) | One CLEAR temporal-recurrence study, 16 configurations / 384 proposed trajectories; not approved or run |
| [Roadmap](ROADMAP.md) | Completed work, closed branches and the next approval boundary |
| [Local source hashes](sources/local_reports.json), [primary-source register](sources/primary_sources.json) | Evidence traceability and honest reading/reproduction limits |
| [Verification](VERIFICATION.md), [checks](verification/checks.json) | Preservation, local links, proposal arithmetic and source-backed numerical spot checks |
| [Previous root README](archive/README-at-33bab60.md) | Exact pre-Stage-8 provenance |

## Completion checklist

- [x] Save the directive and archive the previous root README.
- [x] Consolidate the original investigation through Stage 7B without pooling incompatible effects.
- [x] Separate prospective primary tests, exploratory diagnostics and design-only work.
- [x] Preserve positive dynamic routing/contribution findings and all failed criteria.
- [x] Select research candidates without declaring a winning algorithm.
- [x] Explain sparse activation versus minibatch exposure and protection limits.
- [x] Assess contribution claims against targeted primary prior art.
- [x] Propose one independent validation study with explicit resources, baselines, splits, uncertainty and stop rules.
- [x] Update the root README and current roadmap; preserve dated historical plans.
- [x] Verify documentation, source traceability and preservation.
- [x] Publish the complete consolidation package to GitHub main; stop for review.
- [ ] Obtain separate approval for independent validation; no execution is authorized by this package.

Earlier experimental reproduction remains in the original stage packages. The command in [VERIFICATION.md](VERIFICATION.md) checks **this documentation package only** and never imports a model or runs training. Publication is recorded by the containing Git commit and remote readback; it is not a new experimental result. Work ends at review.
