# Stage 7A recommendation and stopping boundary

**Stage 7A is complete. Stop for review.** The six architectures, both update rules, twelve fresh environments and two paired initializations were implemented and evaluated once after the required checks and measured CPU gate passed. No full prespecified overall-benefit criterion passes. [Complete report](REPORT.md), [all statistical decisions](analysis/statistics.json), [resources](RESOURCES.md).

Fine-grained composition **C remains a useful experimental reference**, with the lowest descriptive prediction MSE under both rules. Its 3.49% A-GEM improvement over routing-matched whole-expert F survives Holm correction, but misses the 10% practical-benefit threshold and fails retention guards in 10/12 environments. C has favorable A1 retention levels and measurable multi-capability contributions, alongside worse early A0 retention and higher full-pipeline CPU. These findings justify preserving the architecture and the evidence; they do not justify promoting it as a validated superior default.

**Mandatory shared architecture D is not supported as the preferred design in this setting.** Its A-GEM prediction is 5.58% worse than C, with Holm-adjusted p=0.0289, and D/C fails retention guards in all twelve environments. D nevertheless has useful shared contributions and an individually supported 20.74% reduction in population-best A1 loss versus E. The served-A1 and adjusted prediction-noninferiority conditions fail, so the overall retention-led claim fails. Shared computation can contribute useful knowledge without improving the complete system's trade-off.

D/C changes mandatory sharing and route count together. The observed disadvantage does not prove that shared experts are inherently harmful, and frozen-update diagnostics do not support attributing all damage to the shared block. The protocol's conditional meaningful-positive-D/C trigger for considering a separate topology ablation was not met. No matched-route-count control was added.

Retain B, E and F as distinct controls: B preserves the historical balanced learner, E tests the stronger nonempty allocation, and F controls for the common path selector when examining composition. Large C/B gains cannot replace the smaller incremental C/F result. Keep acquisition, served retention, available complete-path competence, useful contribution and independent redundancy separate.

## Publication readiness

The repository now supports a reproducible report of a bounded synthetic architecture study with positive, negative and mixed results. It does not establish a superior general continual-learning algorithm, semantic specialization, independent backup capacity, real-data robustness, a working world model/controller or unestablished architectural novelty. DeepSeekMoE supplies the principal fine-grained/shared architectural inspiration; Sparsely-Gated MoE, Mixtral, Switch Transformer and the continual-learning MoE theory inform specific design considerations. This implementation adapts those principles and does not reproduce their LLMs, learned routers or theoretical guarantees.

One observed-context calibration benchmark, one task order, small networks, fixed routing rules and a limited environment sample constrain generalization. The study is evidence for a careful mechanism/architecture report, not a completed broad superiority paper. Failed joint criteria are neither equivalence results nor reasons to suppress the useful effects that were measured.

## Authorized work ends here

- [x] Complete implementation, full preflight and 288 reporting trajectories.
- [x] Preserve the eighteen-test family and twenty retention endpoints; report all failures and positive findings.
- [x] Independently verify source locks, raw geometry, statistics, continuation, resource contracts and historical preservation.
- [x] Prepare complete public results, figures, resource accounting and reproduction artifacts.

Publication of this completed package is the final authorized action. **Do not initiate Stage 7B, learned routing, load-balancing losses, further GEM variants, EMA sweeps, affinity development, migration or new benchmark experiments.** Any subsequent experimental stage requires a separate concrete protocol and user approval. The original GAUSE and standalone protection investigations remain concluded; this result does not reopen them.
