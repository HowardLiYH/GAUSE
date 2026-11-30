# GAUSE mechanism studies and Adaptive Modular GAUSE

> **Research status — 30 November 2026.** The original GAUSE investigation remains closed. The separately authorized **Adaptive Modular GAUSE Stage 3** assignment-stability study is complete and verified: 480 reporting trajectories across twelve fresh environments and 121 passing tests. Ten-update persistence substantially reduced switching, but none of the sixteen primary contrasts met the full prediction/retention criterion. Persistent gated GAUSE did not establish an advantage over persistent competence-only allocation or adaptive balanced matching. Matching remains the working reference. Stage 4 has not started. This is a mechanism study, not a validated superior algorithm or a GAUSE v5 release.

**Start with the [Stage 3 report](research/adaptive_modular_gause_stage3/REPORT.md), [completion checklist](research/adaptive_modular_gause_stage3/README.md), and [reproduction guide](research/adaptive_modular_gause_stage3/REPRODUCE.md).** The [Stage 2 report](research/adaptive_modular_gause/REPORT.md) retains its finding that replay trades online prediction for retention and that A-GEM did not establish universal superiority. The [historical final reassessment](research/final_reassessment/REPORT.md) remains the conclusion of the earlier investigation. Historical supporting documents: [mathematical counterexamples](research/final_reassessment/MATHEMATICS.md) · [literature and publication assessment](research/final_reassessment/LITERATURE_AND_OPTIONS.md) · [preserved historical study index](research/README.md) · [historical reproduction instructions](REPRODUCIBILITY.md).

GAUSE originally investigated whether competition and learned niche affinities could organize a bounded population of learners into useful specialists that retain dormant knowledge. Its historical name is *Generalist-averse Affinity Update for Specialist Emergence*. The subsequent investigation separated affinity concentration, acquired capability, memory capacity, training allocation and causal prediction. These are different properties, and the original evidence did not establish several of the broader claims made about them.

## Adaptive Modular GAUSE: current work and completion checklist

The program follows the verbatim [user research plan](research/adaptive_modular_gause/USER_RESEARCH_PLAN.md), as advanced by the [Stage 3 directive](research/adaptive_modular_gause_stage3/USER_STAGE3_DIRECTIVE.md). The original plan and all Stage 2 artifacts remain unchanged; their earlier authorization boundary is superseded only for this explicitly authorized Stage 3. Boxes are checked only after verified completion.

- [x] Complete and preserve the [Stage 2 knowledge-protection study](research/adaptive_modular_gause/REPORT.md).
- [x] Preserve the Stage 3 directive, prior README, and hashes of all 5,614 prior tracked files.
- [x] Review the intervention and document its mathematics and causal limitations.
- [x] Implement the five-policy × two-update comparison; pass all 121 tests.
- [x] Complete development profiling/preflight and the CPU resource gate.
- [x] Lock the protocol, sources, ten-update interval, and twelve metadata-selected reporting environments.
- [x] Complete and verify all 480 reporting trajectories.
- [x] Complete sixteen primary comparisons, four interactions, retention guards, diagnostics, and eight figures.
- [x] Complete the secondary offline Stage 2 analysis without new training.
- [x] Complete the report and reproduction instructions; preserve negative findings and the failed plotting attempt.
- [x] Publish the verified Stage 3 package to GitHub main and verify the remote commit.
- [x] Stop at the Stage 3 boundary.

See the [detailed Stage 3 checklist](research/adaptive_modular_gause_stage3/README.md) and [publication record](research/adaptive_modular_gause_stage3/PUBLICATION.md).

**Conditional future stages — not started or authorized:** Stage 4 population retention responsibility; Stage 5 functional expert state; Stage 6 adaptation/renewal; Stage 7 modular architectures; Stage 8 M1/M6 integration; Stage 9 independent validation/theory. New routers, affinity/interval sweeps, plasticity renewal, and world-model/control experiments are outside this authorization.

Stage 3 showed that assignment continuity can be controlled without changing the score or protection rule. It did not establish that fewer switches cause better overall learning, or that affinity contributes a reliable advantage. The Stage 2 offline analysis additionally distinguished replay weighting from causally identified loss effects, retained cases where capability improved while serving worsened, and showed that similar expert errors often do not indicate two competent experts. These findings do not validate responsibility transfer. [Full results and limitations](research/adaptive_modular_gause_stage3/REPORT.md).

The exact [README at Stage 2 completion](research/adaptive_modular_gause_stage3/archive/README-at-e646323.md) and [README at the original investigation's closure](research/adaptive_modular_gause/archive/README-at-414b6dd.md) are preserved. The findings below describe the original investigation; Stages 2 and 3 are reported separately above.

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

Code remains available under the [MIT license](LICENSE). The original investigation remains closed; the separately authorized Stage 2 and Stage 3 studies are complete and tracked above.
