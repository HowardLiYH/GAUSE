# Stage 4A.1 design report and independent recommendation

**Completed design-only review, 30 November 2026. No experiments or algorithm implementations were run.** This follows the [approved directive](USER_STAGE4A1_DIRECTIVE.md) and preserves the completed [Stage 4A findings](../adaptive_modular_gause_stage4a/REPORT.md).

**Primary recommendation: Option C—functional expert state (M4), focused on competence uncertainty, freshness and capability versions.** Keep passive transfer deferred. The proposed first empirical question, if separately approved, is whether bounded causal evidence can correctly describe what the population knows and which version a query requests. A positive state-feasibility result would still not establish a benefit from moving retention obligations.

## A concrete problem worth specifying

Use four recurring calibration workloads, with five retained capabilities because A has both old and new versions. Let h₀,…,h₄ be normalized nonlinear functions of observed inputs, hidden as primitives from the learner:

| Capability | Target function |
|---|---|
| A₀ | h₀ |
| B | (h₀+.5h₁)/√1.25 |
| C | (h₀+.5h₂)/√1.25 |
| D | (h₃+h₄)/√2 |
| A₁ | (h₀+h₄)/√2 |

A₀/B/C share an underlying response; D supplies different structure; A₁ recombines familiar components. Old and new A recur with **observable configuration tokens available before the target**, equally for every arm. The precise generator, input dimensions, proposed sequence and evaluator-only information are in [PROBLEM_SPECIFICATION.md](PROBLEM_SPECIFICATION.md).

This is independently motivated by related measurement functions and recurring configurations. It does not force a backup expert or supply true component coefficients to the allocator. An ideal B function can approximate A₀ within an absolute tolerance yet still be too much worse than an accurate incumbent for handover. Actual neural experts may not even transfer across workload labels. Shared structure therefore justifies investigating reuse, not expecting a GAUSE win.

The original balanced map can also create artificial pressure in a three-task family plus a different workload. Any later transfer-benefit claim needs an unbalanced-matching control. We did not alter the historical matching implementation or benchmark.

## Old and new versions within the same memory budget

Give A₀, A₁, B, C and D separate immutable evidence buckets. Allocate all five from the outset. Data from A₁ never overwrite A₀; actual A₀ returns refresh A₀. Prediction uses the observed version to look up a version-specific EMA column. Unknown context remains unknown: detecting drift is not proof of version identity.

| Proposed persistent storage | Bytes |
|---|---:|
| 5 capabilities ×7 replay examples ×112 bytes | 3,920 |
| 5 capabilities ×16 assessment examples ×112 bytes | 8,960 |
| Capability records, version IDs, timestamps, EMA and global state | 1,456 |
| **Total** | **14,336** |

This is exactly the historical 128-example byte allowance, now holding **115 examples plus metadata**. It is not extra free memory. Two width-16 experts still use 448 trainable parameters. The sixteen assessment slots split into eight repeatedly inspectable discovery examples and eight audit examples that cannot be reused as fresh evidence. Quality feedback is partitioned, not increased. All details and every metadata field are counted in [VERSION_VERIFICATION.md](VERSION_VERIFICATION.md).

The trade-off is fewer replay examples per capability: seven rather than the historical 32. Capacity for storing versions does not guarantee capacity for learning them. Small noisy assessment still cannot certify full-distribution competence. If the budget leaves the manager uncertain, that is an informative failure rather than permission to borrow independent evaluator data or enlarge storage.

The mathematical information contract shows why an old/new task sharing identical observable context can be impossible to retrieve correctly. For equally likely target values +1 and −1, any pre-target prediction a has mean squared error a²+1≥1, even with two perfect stored experts. Observable version tokens address that identification problem; they do not solve retention or sampling uncertainty.

## What changes in our architectural interpretation?

Aim for **useful specialization**, assessed through prediction, retained capability, retrieval and resource costs. Functional specialization, parameter isolation, reusable representations and independent backups are distinct. Stage 4A does not prove that excessive specialization caused the lack of substitutes.

Three mechanisms remain separate: passive transfer moves an existing obligation; active migration pays to develop a copy; composition lets tasks reuse shared computations. One shared module is a common dependency, not two independent backups. The [architecture/mathematics analysis](ARCHITECTURE_AND_MATHEMATICS.md) provides explicit fixed-capacity alternatives, migration cost conditions, non-additive capacity examples, M2 assumptions and M3 constraint distinctions. No new allocator, protection method, module library, router, copy or distillation implementation was added.

The [targeted literature review](LITERATURE.md) revisits the requested methods and adds close recurring-concept comparisons. It identifies strong prior art for modular reuse, consolidation and functional state. GRAPA, CaRE, the complete ECCV routing method and some recurrence methods still need deeper method/code comparisons before any novelty claim. This work supports a research specification, not a superior-algorithm or architectural-novelty claim.

## Comparison of the five research options

| Option | Scientific motivation and mathematical depth | Novelty risk | Feasibility/resources and unresolved assumptions | Architecture relevance / decision |
|---|---|---|---|---|
| **A. Passive transfer in reusable tasks** | Tests whether existing adequate copies permit useful release; coverage, retrieval and projection geometry provide a precise question | High: selective protection and capacity reuse have substantial precedent | Small CPU models are feasible in principle; unknown activation rate and reliable verification are prerequisites. Requires unbalanced-allocation control and equal evidence budgets | Directly targets the retention pillar, but **defer** until state and opportunity gates pass |
| **B. Active migration** | Studies the value of paying for future flexibility; non-myopic benefit versus current update cost and preservation constraints | High: Progress & Compress and consolidation already separate learning/storage | Additional learning, teacher evaluation and verification; must replace ordinary updates or explicitly match compute. Depends on future demand and generalization beyond tiny replay sets | Potentially meaningful if backups are absent, but **defer as a separate mechanism**, not a workaround for a failed passive gate |
| **C. Functional state / M4** | Establishes identifiable versions, honest competence uncertainty, evidence freshness and retrieval conditions; bounded-memory information trade-offs are mathematically substantive | High for generic state tracking; a specific fixed-budget feasibility result could be defensible | Lowest incremental scope: observe existing learning rules under an explicit interface. Requires reliable metadata, a measured byte cap and sufficient declarations to evaluate errors. May fail through uncertainty | **Primary recommendation.** A prerequisite shared by responsible retention, migration and modular reuse |
| **D. Earlier compositional architecture** | Tests whether whole-task ownership is too coarse; dependency-aware protection and shared failure matter | Very high: MoRAM, LMC, MNTDP, TRGP and related methods are close | A tiny fixed library fits the parameter cap, but representation learning, heads, selection and protection add confounds and work. Latent factors may be unidentifiable | Strong long-term relevance; **defer** until the capability/evidence contract is sound and one architectural hypothesis is isolated |
| **E. Discontinue this transfer mechanism** | Prevents further heuristic development unsupported by opportunities or evidence | No new-method novelty claim; transparent negative result remains useful | Lowest cost. Does not require proving universal impossibility | **Default stopping outcome** if independently motivated settings still lack opportunities or verifier reliability within budget |

The recommendation selects C, not all four active research paths. The concrete regression setting is a possible testbed for C; merely specifying it does not authorize building it. Observable changes in dynamics remain a future world-model motivation only.

## Roadmap and stopping conditions

1. **Now:** review this specification, especially the observable-version assumption, reduced replay allocation, withheld evidence and the distinction between state feasibility and algorithm benefit. All design deliverables are complete; stop here.
2. **Only after separate approval:** implement an isolated, observer-only M4 feasibility study. The proposed bounded gate uses 24 development trajectories with matching and A-GEM/SGD references. No responsibility transition is enabled. [Conditional protocol](CONDITIONAL_PROTOCOLS.md).
3. **If evidence is insufficient or too uncertain:** report that result and stop; do not increase memory, adjust coefficients, relax relative tolerance or tune the benchmark to obtain activations.
4. **If state feasibility passes:** return for review. Separately require useful, retrievable backup opportunities across environments and assess the balanced/unbalanced confound before proposing a prospective passive-transfer comparison.
5. **If passive opportunities remain absent:** prefer E for this mechanism. Consider B or D only through a separately justified proposal with prior-art and resource controls. No automatic migration to a more elaborate architecture is warranted.

Development declaration/activation thresholds are practical gates, not independent statistical evidence of benefit. A full future experiment would need fresh environments, locked version-specific retention endpoints and strong baselines; the conditional document deliberately does not claim that those steps are already done.

**Stopping boundary:** Stage 4A.1 design is complete. Stage 4B, empirical M4, active migration, new M2/M3 methods, compositional implementation and world-model/control experiments remain unstarted and unauthorized. The next action belongs to the user's review.
