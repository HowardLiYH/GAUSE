# Evidence gates and conditional protocols

**No implementation, stream generation, neural training or empirical gate was executed.** These specifications are proposals for review. Approval of Stage 4A.1 is not approval of any item below. The Stage 4A no-go on the historical benchmark remains unchanged.

## Recommended next empirical question, if separately approved: M4 state feasibility

Can the fixed-byte version/evidence record reliably distinguish adequate, inadequate and unknown capabilities before any responsibility policy acts on it?

The proposed first study uses the [concrete five-capability specification](PROBLEM_SPECIFICATION.md), twelve 100-update visits, two independent width-16 experts, balanced matching as working allocator, and historical-recipient A-GEM plus SGD references. Version-indexed evidence, input context and the quality-data split are common to both. All responsibility decisions remain **observer-only**: no handover, migration, new router or policy response to a verifier declaration. Existing labels/EMA still govern baseline prediction/allocation under the explicitly revised interface.

Use six fresh development environments and two initializations: 6×2×2 updates =**24 proposed trajectories**, not a benchmark sweep. Seeds must be audited and locked by metadata before generation; no seeds or environments were generated in Stage 4A.1. There is one primary observed-context setting. At saved future states, an evaluator-only query test can hide the version token and independently randomize old/new query identity to expose the pre-target ambiguity bound. This is a fixed-state information diagnostic, not a newly trained unknown-context algorithm or an additional success condition.

No new allocator/protection library is needed for this initial question beyond explicit capability indexing. The old sources must remain preserved and all future interface changes isolated. Test data-channel separation, timestamp causality, five immutable buckets, the exact 14,336-byte packed memory, one committed baseline update per step, audit-block consumption, no evaluator leakage, and first-observation/unknown/exhausted-capacity behavior before dispatch. Those implementation tests are also not run now.

### Endpoints and development gates

Measure per-expert/version loss-estimation error, absolute and joint adequacy declarations, false declarations, missed adequate capabilities, unknown/stale deferral, availability of unconsumed audit evidence, and version-identification accuracy on contexts actually provided. Track both old-A and new-A served/population loss, including first predictions on recurrence. Compare discovery and audit outcomes at .25/.50/.75 without choosing a threshold post hoc. The primary operational threshold remains .50.

Independent probes assess declarations but never feed the manager. Reference measurements have their own finite error. Initializations are averaged within each environment; checkpoints/queries are repeated measurements, not independent replications. Report all six environments and explicit denominators, including zero-declaration cases.

Proposed **development readiness** requires:

1. Zero wrong-version insertions, evaluator leaks, overwritten required-version buckets or byte-budget violations.
2. At least twenty model-capability declaration opportunities in at least four of six environments, with both independently adequate and inadequate states represented across those environments. A declaration opportunity is an eligible scheduled check, not eight samples counted as eight independent decisions.
3. At the primary threshold, false-adequacy fraction ≤10% among actual positive declarations and detection of ≥50% of independently adequate eligible states in each of at least four environments. All other environments and uncertainty fractions remain reported. If denominators are absent, readiness is **not established**, rather than assigning 100% accuracy.
4. No assertion of a version-specific verified result on an unknown-context query, and enough fresh audit blocks to evaluate prospective decisions rather than repeatedly consuming the same block.

These are proposed practical activation/information criteria, not confidence guarantees, statistical evidence of algorithmic benefit or sufficient safety for transfer. The numerical tolerances are untuned and explicitly reviewable. Failure yields a budget/verification feasibility result; do not tune buffer sizes, weaken margins or alter the generator until the gate passes. A pass returns to the user for review; it does not automatically launch Stage 4B.

The future job must remain CPU-first, at most two workers/one numerical thread each, and within a **single 7,200 CPU-second ceiling** covering implementation tests, profiling, failed attempts, trajectories and analysis. A possible reservation is 900 tests/profiling, 2,400 development, 900 analysis/audit, 600 failure reserve, with the remainder unallocated. These are limits, not measured runtime estimates; profiling and a conservative resource gate must precede any launch. No GPU, robot or paid data is implied by this regression design.

## Conditional passive-transfer study, later only

Passing M4 does not create backup capability. Retain the previous opportunity gate: at least five full causal handover-eligible decisions in at least four of six independent development environments, with independent adequate-substitute confirmation in ≥90% of those candidates, version evidence valid and unchanged selection rule retrieving the receiver. Report sampling and uncertainty; this is an activation gate, not an efficacy claim. It may fail even in the compositional setting.

Before a benefit claim, address the unequal-family allocator confound. A later proposal should compare balanced and unbalanced matching with the same score/switching semantics, alongside H historical-recipient A-GEM, U uniform historical A-GEM, F fixed verified responsibility, D dynamic verified responsibility and S SGD. F and D must share first-establishment and assessment procedures. All arms get the same context, 115 stored examples, 1,456-byte metadata, quality split, query allowance and compute accounting. U is explanatory; beating uniform protection alone is insufficient.

A full prospective design would be 5 arms×2 allocator references×12 fresh environments×2 initializations =240 trajectories for the observed-version setting, with D−F and D−H under each allocator as a four-test primary family. No migration or module-architecture change belongs in this comparison. Preserve the prior 10% prediction-improvement margin, environment-level paired analysis, Student-t intervals/Holm screening, at least 8/12 environments and every prespecified stratum improving, and all retained-capability/served-performance guards. Explicit old/new-A endpoints must supplement any historical aggregate that tracked only current A. Lock their formulas, acquisition references, allowable degradation and multiplicity before data; this full trial is **not implementation-ready or authorized** while those versioned endpoints and prior-art gaps remain open.

The initial M4 gate and any later study do not share an automatic budget entitlement. Any later trial needs separate authorization and fresh compute accounting. If opportunities exist only because balanced matching forces a three-task family to split, report that dependence; do not claim the transfer mechanism improves the stronger unbalanced reference.

## Other mechanisms: conceptual comparison requirements, not launch protocols

| Mechanism | Necessary future comparison | Essential stop condition |
|---|---|---|
| Active migration | Passive/no migration, migration replacing ordinary updates, and an equal-compute replay/consolidation control; teacher and protection-state bytes counted | No full-distribution receiver evidence, no predictable future value, or migration costs erase improvement |
| Compositional library | Fixed monolith, independent experts and fixed module/head designs under common parameter/storage/work caps; reuse and shared-failure diagnostics separate | Benefit depends on free growing modules, oracle components, extra heads/router capacity or uncounted training |
| New M2/M3 rules | Change one mechanism at a time; preserve simple unbalanced assignment and established projection/replay controls | Improvements explained by unequal information/resource budgets or only local constraint metrics |
| Dynamics/world models | Observable context and system-identification baselines, then separate rollout/control endpoints | Regime unidentifiability, insufficient excitation, or prediction results presented as control evidence |

None of these paths is authorized by preparing the table. The present recommendation selects M4 state feasibility as the primary direction; all other mechanisms remain deferred.
