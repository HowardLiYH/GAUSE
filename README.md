# GAUSE mechanism studies and Adaptive Modular GAUSE

> **Research status — 30 November 2026.** The original GAUSE investigation remains closed. **Adaptive Modular GAUSE Stage 6A is complete: an offline capability-protection diagnosis, with zero new training updates.** Aggregate A-GEM protection often conceals individual sampled-capability conflicts, but separate constraints do not eliminate replay/probe mismatch or establish a retention repair. One optional GEM experiment is proposed for separate approval. **Fine-grained and shared-module architecture development is the next major milestone**, independent of that experiment succeeding or being run. Balanced matching remains the working reference; Stage 5C's nonempty prediction benefit and failed retention gate remain unchanged. No validated superior algorithm, established novelty or GAUSE v5 release is claimed.

**Start with the [Stage 6A report](research/adaptive_modular_gause_stage6a/REPORT.md), [recommendation](research/adaptive_modular_gause_stage6a/RECOMMENDATION.md), [mathematics](research/adaptive_modular_gause_stage6a/MATHEMATICS.md), [design review](research/adaptive_modular_gause_stage6a/DESIGN_REVIEW.md), [literature](research/adaptive_modular_gause_stage6a/LITERATURE.md), [conditional Stage 6B protocol](research/adaptive_modular_gause_stage6a/STAGE6B_PROPOSED_PROTOCOL.md), [MoE architecture roadmap](research/adaptive_modular_gause_stage6a/ROADMAP.md), [reproduction](research/adaptive_modular_gause_stage6a/REPRODUCE.md), [resources](research/adaptive_modular_gause_stage6a/RESOURCES.md) and [checklist](research/adaptive_modular_gause_stage6a/README.md).** Earlier [Stage 5C](research/adaptive_modular_gause_stage5c/REPORT.md), [Stage 5A.1](research/adaptive_modular_gause_stage5a1/REPORT.md), [Stage 5A](research/adaptive_modular_gause_stage5a/REPORT.md), [Stage 4A.1](research/adaptive_modular_gause_stage4a1/REPORT.md), [Stage 4A](research/adaptive_modular_gause_stage4a/REPORT.md), [Stage 3](research/adaptive_modular_gause_stage3/REPORT.md), [Stage 2](research/adaptive_modular_gause/REPORT.md) and the [historical final reassessment](research/final_reassessment/REPORT.md) remain preserved.

**Settings correction:** Stages 2–3 used learning rate **.1** and matching switch cost **.03**; Stage 5A used **.03** and **.1**, plus a different EMA scoring source. The earlier description of these settings as inherited was inaccurate. Within-Stage-5A comparisons remain paired, but cross-stage differences are not controlled estimates of the new benchmark or M4 mechanism. [Exact provenance and implications](research/adaptive_modular_gause_stage5a1/PROVENANCE.md).

GAUSE originally investigated whether competition and learned niche affinities could organize a bounded population of learners into useful specialists that retain dormant knowledge. Its historical name is *Generalist-averse Affinity Update for Specialist Emergence*. The subsequent investigation separated affinity concentration, acquired capability, memory capacity, training allocation and causal prediction. These are different properties, and the original evidence did not establish several broader historical claims.

## Adaptive Modular GAUSE: current progress

The program follows the verbatim [user research plan](research/adaptive_modular_gause/USER_RESEARCH_PLAN.md) through separately authorized stages. The [Stage 6A directive](research/adaptive_modular_gause_stage6a/USER_STAGE6A_DIRECTIVE.md) authorizes the completed offline diagnosis; the [roadmap addition](research/adaptive_modular_gause_stage6a/USER_ROADMAP_ADDITION.md) prioritizes substantive modular architecture development. Earlier checklists remain historical records; the current status is below.

- [x] Complete and preserve Stages 2, 3, 4A, design-only 4A.1, empirical 5A and offline 5A.1.
- [x] Complete Stage 5C: 432 trajectories, consistent calibration prediction gains, failed joint prediction/retention gate, and preserved verification/artifacts.
- [x] Fix Stage 6A's offline protocol, source lock and CPU resource gate; pass eight pure mathematical tests.
- [x] Inspect 96 saved trajectories, 11,424 usable states and 115,200 original trace steps without new training.
- [x] Diagnose historical membership, replay representation/version consistency, aggregate cancellation and residual finite-step/distribution interference across capabilities and phases.
- [x] Verify numerical projections, independent aggregate estimates and preservation of previous evidence.
- [x] Complete the mathematical derivation, literature review, design review and conditional Stage 6B protocol; conclude Stage 6A.
- [x] Add all four required Stage 7A architectures, resource accounting and separate activation/training/protection contracts to the roadmap.
- [ ] Implement or run Stage 6B — not started; separate approval required.
- [ ] Implement or run Stage 7A — not started; separate approval required; does not depend on Stage 6B superiority.
- [ ] Run Stage 4B or responsibility transfer — remains deferred.

Stage 6A finds that the recorded A1 holder usually remains its best expert and receives version-correct A1 replay when updated. In nonempty A-GEM's dormant A1 window, aggregate feasibility conceals an individual sampled A1 conflict in **44.03%** of eligible saved-state observations, averaging within environments. Individual projection repairs those sampled constraints and retains about **87.51%** of current first-order descent across the dormant window, but independent A1 probe-conflict frequency does not improve (**53.75% to 54.03%**). An exploratory magnitude analysis is more favorable, while replay mismatch and finite-step harm remain. These are offline diagnostic findings, not evidence of GEM retention superiority. [Complete denominators, positive and negative findings](research/adaptive_modular_gause_stage6a/REPORT.md).

**Next major milestone: Stage 7A modular architecture.** Prioritize the fine-grained segmentation and dedicated shared experts of DeepSeekMoE, alongside Sparsely-Gated MoE, Switch and Mixtral. Compare a width-32 monolith; two independent width-16 experts; four width-8 experts with top-2 activation; and one width-8 shared expert plus three width-8 routed experts with one routed active. Each starts with **448 expert parameters**; routers, heads, evidence, temporary state and learning computation are additional accounted resources. Prediction activation and permission to update are distinct. No privileged latent components or true task-family grouping may guide the architectures. [Detailed roadmap and approval boundaries](research/adaptive_modular_gause_stage6a/ROADMAP.md).

Stage 5C changed only the feasible ownership-map set. In versioned calibration, nonempty matching spent about **98%** of post-prefix rounds grouping the A/B/C parents together and D separately. It improved prediction by **14.63% with SGD and 19.49% with A-GEM**, improving all twelve environments under each rule, but A1's population-best loss before recurrence worsened beyond the protected tolerance in **10/12 SGD and 8/12 A-GEM environments**. Unrestricted matching also improved calibration prediction, while concentrating all ownership in one expert about a quarter of the time and incurring additional retention failures. No universal winner or equivalence result is established. [Complete paired effects, uncertainty and guards](research/adaptive_modular_gause_stage5c/REPORT.md).

**Stages 5C and 6A are concluded.** Retain balanced matching as the working reference and nonempty matching as a promising experimental comparator. Stage 6A completed the selective-protection design review; its optional Stage 6B test remains unexecuted. Flexible assignment does not measure neural capacity. No further M2/M4 sweep, responsibility transfer, migration, MoE/shared-expert implementation, expert expansion or world-model/control experiment has started.

In Stage 5A.1, the fixed blend reduced saved-state capability-selection regret by **92.8% with SGD and 85.7% with A-GEM**, improving all six environments under each rule. These are hypothetical capability-query comparisons, principally about dormant capabilities; the hybrid uses EMA unchanged for active capabilities and does **not** establish improved served predictions. Balanced assignment-cost regret improved **36.9% with A-GEM** but worsened **3.2% with SGD**, so no candidate passed the joint criterion across both update rules. [Full results and limitations](research/adaptive_modular_gause_stage5a1/REPORT.md).

The earlier Stage 5A absolute-adequacy finding remains unchanged: freshness-aware declarations passed in only 1/6 environments under each rule, and audit-assisted declarations detected only about 10% of independently adequate states despite low false-declaration fractions. Comparative ranking, absolute adequacy and safe transfer are separate information requirements. The new hybrids do not retrospectively change those tests or certify retention.

The Stage 5A.1 recommendation to investigate allocation separately led to the authorized Stage 5C feasible-set study above. Its offline blend remains an exploratory information result, not a deployed allocation or serving policy. Stage 5A’s failed adequacy gate and Stage 5A.1’s failed joint comparative-decision gate remain unchanged.

Stage 3 reduced switching with ten-update persistence, but none of its sixteen primary contrasts met the full prediction/retention criterion. Stage 4A corrected the redundancy definition: unequal experts can both be adequate, while similar errors can both be poor. Nevertheless, matching + A-GEM had only 11/2,592 inactive current-capability records with two adequate experts at the 50% zero-predictor threshold in Stage 2, and 0/5,184 in Stage 3. All positive matching redundancy was concentrated in one Stage 2 environment and initialization. None passed the full useful-release/retrieval requirements across the tested thresholds and replay-capacity diagnostics. These are descriptive saved-state observations, not independent checkpoint replications or a universal impossibility result. Small causal buffers also produced false substitute declarations; old/new task versions exceeded the four-label memory/retrieval contract. [Full evidence and limitations](research/adaptive_modular_gause_stage4a/REPORT.md).

The Stage 4A.1 design became the separately implemented Stage 5A synthetic calibration benchmark: five retained capabilities, including distinct old/new A versions, use seven replay and sixteen assessment examples each. The actual packed evidence/manager payload is **14,336 bytes**, including 1,456 bytes of version, assessment and routing metadata; 448 model parameters and process overhead are counted separately. Explicit version context is common to both update rules. This is synthetic supervised mechanism research, not real sensor validation or a world-model/control experiment. Correct provenance and version separation did not establish reliable competence declarations. [Storage and information contract](research/adaptive_modular_gause_stage5a/MEMORY.md).

The historical A-GEM baseline protects an inactive task in its **recorded historical recipient**, not every old task in every expert. Uniform protection is a separate proposed control. Moving a responsibility label cannot create competence, and aggregate A-GEM constraint removal need not enlarge the feasible update set. A capability ledger, causal evidence, receiver costs and retrieval must be specified before any prospective test. None of these proposed mechanisms was deployed in Stage 4A.

Exact previous READMEs are preserved at [Stage 5C completion](research/adaptive_modular_gause_stage6a/archive/README-at-ca57925.md), [Stage 5A.1 completion](research/adaptive_modular_gause_stage5c/archive/README-at-5aa2a58.md), [Stage 5A completion](research/adaptive_modular_gause_stage5a1/archive/README-at-27d5380.md), [Stage 4A.1 completion](research/adaptive_modular_gause_stage5a/archive/README-at-da90578.md), [Stage 4A completion](research/adaptive_modular_gause_stage4a1/archive/README-at-1e83119.md), [Stage 3 completion](research/adaptive_modular_gause_stage4a/archive/README-at-5e44e0c.md), [Stage 2 completion](research/adaptive_modular_gause_stage3/archive/README-at-e646323.md) and [original investigation closure](research/adaptive_modular_gause/archive/README-at-414b6dd.md). The findings below describe the original investigation; Adaptive Modular GAUSE stages are reported separately above.

## What the completed investigation found

| Stage | Finding and scope |
|---|---|
| [Mathematical and implementation audit](research/initial_review/audit/02_math_and_implementation_audit.md) and [reconciliation](research/reconciliation/REPORT.md) | At least eight historical update loops differed materially. Evaluation timing, feedback, capacity and score semantics needed explicit contracts; there was no single canonical GAUSE algorithm behind all headlines. |
| [SI null and matched memory](research/reconciliation/REPORT.md) | A random-winner null produced mean Specialization Index around .66, comparable to the historical .650 headline. In the audited slot-memory test, a monolith with the population's six total slots scored .253 post-reactivation versus the population's .283. |
| [Capacity-matched linear pilot](research/linear_pilot/RESULTS.md) | Capability protection was real, but V4's learned parameter trajectory matched simple fixed ownership up to learner relabeling. Its small prediction difference came from serving ties. |
| [Neural go or no go](research/neural_pilot/REPORT.md) | Shared neural parameters made allocation nontrivial. Homogeneous benefits were uncertain, heterogeneous results were unfavorable, and the joint prediction/retention criterion failed. |
| [Assignment discovery and continuation](research/assignment_followup/REPORT.md) | Matching found all tested groupings; V4 missed some. Continued V4 adaptation after discovery showed no reliable general benefit. Freezing was not universally beneficial either. |
| [Quality-gated competition](research/quality_gate/REPORT.md) | The gate repaired a specific affinity-induced exclusion of a better current learner, but did not establish a reliable overall advantage over ordinary matching and failed retention guards. |
| [Interference-aware allocation](research/interference_allocation/REPORT.md) | Accounting for prospective damage substantially improved gain-only allocation. Nevertheless, the tested gain-minus-damage rule lost to ordinary matching in every paired environment and failed its retention guard. |
| [Final privileged diagnostic](research/privileged_rollout/REPORT.md) | Fresh, larger assessment samples—including privileged access to dormant-task distributions—improved estimation and modestly improved prediction. Matching still won all six environments under both return conditions. |

The positive findings concern capability protection, useful division of work in some settings, and the benefit of accounting for damage relative to gain-only allocation. They do not establish that competitive affinity is necessary or that the tested modifications outperform a strong simple assignment baseline.

In the final controlled synthetic neural benchmark, primary pre-update prediction MSE was:

| Allocator | Unchanged tasks | After drift |
|---|---:|---:|
| Ordinary matching | .21685 | .35497 |
| Practical gain minus damage | .24242 | .41560 |
| Privileged gain minus damage | .23443 | .39723 |

The privileged rule's mean paired relative disadvantages were **8.43%** (95% interval 1.58–15.28%) and **11.77%** (2.10–21.43%), averaging initializations within six environments. It failed the retention guard in both conditions. Its roughly 3–4% improvement over the practical rule fell below the predefined 10% practical-benefit margin. These are small, synthetic, adaptively developed benchmark results, not a universal ranking of allocation methods. [Full comparisons and limitations](research/privileged_rollout/REPORT.md).

## How historical claims should now be read

| Historical claim | Current interpretation |
|---|---|
| Reward-independent allocation is the defining condition for retention | Unsupported as a universal principle. A reward-sensitive policy can protect a dormant specialist, and a fixed map can put incompatible tasks on insufficient capacity. Retention depends on damaging updates to the stored representation and successful retrieval. |
| Competition alone establishes useful emergent specialization | Affinity concentration does not establish useful complementary capabilities. The experiments must separately measure acquired skills, coverage, retention and causal prediction. Useful division of work was observed, but simple ownership or matching often explained it. |
| A high Specialization Index proves the competition mechanism works | SI measures concentration. Random reinforcement can reproduce the λ=0 headline without scores or task information; SI alone does not establish predictive benefit or superiority over other methods. |
| Historical population retention was capacity matched | Matching per-learner capacity did not match total population memory. The six-slot control removed that apparent advantage in the audited slot benchmark. This finding does not imply that all neural effects reduce to memory capacity. |
| Competitive exclusion guarantees useful coverage, convergence or retention | The ecological analogy and simplified game arguments do not prove those properties for the coupled learner/router dynamics. Valid exponential-weight identities or expert-weighting bounds do not automatically become GAUSE prediction or retention guarantees. |

See the [original audit](research/initial_review/audit/02_math_and_implementation_audit.md) and [final mathematical reassessment](research/final_reassessment/MATHEMATICS.md). The latter explains population-minimum blindness to developing learners, omitted positive transfer, summed damage, mandatory negative-utility updates and the difference between immediate utility and future performance. More switching was observed in the utility allocators, but **switching was not established as the cause** of their performance gap.

## Historical real data and later synthetic experiments

The repository contains several distinct bodies of work:

- **Historical real-data materials:** domain data and experiments involving finance, weather, solar, traffic and air quality, together with reported gas-sensor and image-benchmark studies. These remain under [data](data/README.md), [experiments](experiments/README.md), [results](results/README.md) and the [historical release notes](CHANGELOG.md). Their presence does not certify every historical headline: the audit identified synthetic or illustrative performance calculations in some pipelines and other interpretation issues. The closure did not independently rerun every historical real-data experiment.
- **Later controlled mechanism studies:** the tabular, linear and neural studies under [research](research/README.md) and [mechlab](mechlab/README.md). The final neural benchmark uses generated, labeled regression tasks, two learners, four tasks, recurring blocks and one specified drift pattern. It is not a real-data, label-free, physical world-model or closed-loop control result.

The former “100% real data” repository-wide framing is therefore inappropriate. Each study's protocol, generator, feedback model and resource accounting determine what its results support.

## Scope of closure and publication readiness

The original **M1–M6 program concluded before every proposed mechanism was comprehensively investigated**. Focused scoring/allocation comparisons were completed, but the full method-selection, allocation-sharing, affinity-dynamics, trigger-response and factorial/generalization programs were not. The [status table](research/README.md#mechanism-program-at-closure) distinguishes completed work from unexecuted proposals; those proposals are historical records, not an active roadmap.

The completed work supports a transparent technical report and reproducibility archive. It does not currently justify a new-algorithm paper claiming reliable superiority, a universal retention theory, or unestablished novelty. A broader mechanism publication would need a sharper contribution beyond this repository and additional independent theoretical or empirical evidence. None is initiated by this closure. [Publication assessment and prior-art overlap](research/final_reassessment/LITERATURE_AND_OPTIONS.md).

## Repository and provenance

| Location | Purpose |
|---|---|
| [research](research/README.md) | Completed audits and controlled studies, including source locks, raw records, figures and final reassessment |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Current verification guidance and version-pinned reproduction references |
| [src](src) and [experiments](experiments/README.md) | Preserved historical implementations and experiment entry points |
| [paper](paper/README.md) | Historical manuscripts, explainer PDFs and figures; their older claims are superseded where discussed above |
| [docs](docs/README.md) | Documentation index distinguishing current conclusions from historical proposals and claims |
| [Archived pre-closure README](docs/archive/pre-closure-4f1874a/README.md) | Exact prior README, retained with its original claims for provenance; not the current scientific position |
| [Documentation closure record](docs/DOCUMENTATION_CLOSURE.md) | Versioned archive, verification scope and preservation of experimental artifacts |

For citations, identify the repository commit and the specific report or historical implementation used. The final reassessment is a repository technical report; this page makes no claim of journal/conference acceptance or an arXiv identifier. Historical submission checklists do not establish publication readiness.

Code remains available under the [MIT license](LICENSE). The original investigation remains closed. The separately authorized Stages 2, 3, 4A, design-only 4A.1, empirical Stage 5A, offline Stage 5A.1, flexible-allocation Stage 5C and offline Stage 6A are complete. Stage 5C found a calibration prediction benefit but no policy passed its joint prediction/retention gate. Stage 6A proposes one bounded protection test and prioritizes modular architecture; Stage 4B, Stage 6B and Stage 7A implementations remain unstarted and require separate authorization.
