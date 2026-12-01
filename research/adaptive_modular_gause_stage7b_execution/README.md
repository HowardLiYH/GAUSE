# Stage 7B — learned sparse routing execution

**Completed and verified; stopped for review. No prespecified overall-benefit criterion passed.** G's prediction means are 0.9–4.5% higher in the eight planned comparisons; none is significant after Holm correction. All comparisons fail retention guards in all twelve environments.

Separately authorized implementation and reporting for the [approved v1 protocol](../adaptive_modular_gause_stage7b/PROTOCOL.md) at `ff0f28c7c6dc3fa9aec15d9e04a06182a902af79`. The [approval](USER_APPROVAL.md) supersedes the preserved design package's pending-approval wording. The original GAUSE mechanism investigation remains closed.

Start with the [complete report](REPORT.md), [recommendation and stop boundary](RECOMMENDATION.md), [implementation](IMPLEMENTATION.md), [verification](VERIFICATION.md), [measured resources](RESOURCES.md) and [reproduction instructions](REPRODUCE.md).

The eight configurations A–F, H and G are crossed with SGD/A-GEM, twelve independent environments and two paired initializations: 384 reporting trajectories. G has four width-seven experts plus a 52-parameter linear top-2 gate, 444 total trainable parameters, selected-softmax weighted composition and one causal joint update per round. H preserves the corresponding EMA path selector at identical expert width. All use 14,336 evidence/manager bytes.

## Evidence map

- [Approved mathematics](../adaptive_modular_gause_stage7b/MATHEMATICS.md), [protection contract](../adaptive_modular_gause_stage7b/PROTECTION.md), [evaluation criteria](../adaptive_modular_gause_stage7b/EVALUATION.md), [methodological limitations](../adaptive_modular_gause_stage7b/DESIGN_REVIEW.md), [architectural literature](../adaptive_modular_gause_stage7b/LITERATURE.md).
- [23 unit tests](tests), [passed test log](verification/tests_final.log), [exact parity and continuation](verification/preflight_checks.json), [extra numerical/resource checks](verification/preflight_extras.json), [CPU gate](verification/preflight.json), [source lock](configs/source_lock.json).
- [All preflight records](results/preflight), [all reporting records](results/reporting), [CPU ledger including prior work](results/resource_ledger.jsonl).
- [Statistical results](analysis/statistics.json), [all guard rows](analysis/guards.csv), [guard failures](analysis/guard_failures.csv), [per-environment values](analysis/environments.csv), [resource counters](analysis/resources.csv), [routing diversity](analysis/routing_distribution.csv), [router drift](analysis/router_drift.csv), [router gradients](analysis/router_gradients.csv), [weighted/unweighted probes](analysis/routing_probes.csv), [figures](figures).
- [Final verification](verification/final_checks.json), [prior-file provenance](verification/prior_files_sha256.json), [previous root README](archive/README-at-ff0f28c.md).

## Progress checklist

- [x] Preserve the approved protocol, execution boundaries and previous results.
- [x] Implement G and H while preserving A–F's learning behavior.
- [x] Verify selected-softmax gradients, causality, permissions, current-function replay and versioned metadata.
- [x] Pass 23 tests, twelve complete A–F parity comparisons and sixteen checkpoint continuations.
- [x] Measure actual scratch, model/evidence sizes and computational work.
- [x] Complete all sixteen full preflight trajectories and pass the 7,200-CPU-second gate.
- [x] Freeze sources, methods, seeds, analysis and passed checks before fresh reporting.
- [x] Complete the single 384-trajectory reporting study.
- [x] Independently verify every artifact, endpoint, eight-test Holm family and 1,920 guards.
- [x] Prepare positive and negative findings, diagnostics, figures and measured resources for publication.
- [x] Update the public README and publish the complete package to GitHub main; stop for review.

No Stage 7C, extra router variant, freezing, balancing loss, new GEM mechanism, EMA/affinity sweep, shared-expert refinement or new benchmark is authorized. Contribution consolidation and independent validation require a separate decision. The checkpoint and oracle diagnostics do not themselves establish novelty or world-model/control performance.

[Package integrity](verification/package_audit.json), [artifact manifest](artifacts_manifest.json) and [final charged resources](verification/resource_final.json) complete the publication record.
