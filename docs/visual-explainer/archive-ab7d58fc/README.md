<p align="center">
  <img src="assets/learning-allocation/mark.svg" width="72" alt="Learning Allocation logo">
</p>

<h1 align="center">Learning Allocation</h1>

<p align="center">
  <strong>From Sparse Activation to Learning Allocation</strong><br>
  An empirical study of resource-constrained modular continual learning<br>
  <a href="https://github.com/HowardLiYH">Yuhao Li</a>
</p>

<p align="center">
  <a href="https://HowardLiYH.github.io/learning-allocation/"><strong>Project page</strong></a> ·
  <a href="paper/learning-allocation/output/pdf/learning-allocation-paper.pdf">Paper</a> ·
  <a href="paper/learning-allocation/output/pdf/learning-allocation-brief.pdf">One-page brief</a> ·
  <a href="https://HowardLiYH.github.io/learning-allocation/#video">Video overview</a> ·
  <a href="#what-we-found">Findings</a> ·
  <a href="research/README.md">Evidence index</a> ·
  <a href="REPRODUCIBILITY.md">Reproduce</a> ·
  <a href="docs/README.md">Start here</a>
</p>

![Stored capacity, prediction activation and learning allocation are separate decisions.](assets/learning-allocation/cover.svg)

> **Research status:** the experimental program is complete. The manuscript is an **author-review draft**, supported by a preserved research archive. The results do not establish a reliably superior algorithm. **Learning Allocation** is the new project identity; GAUSE remains the name of the historical method and implementations.

[Watch the 2:42 narrated overview](https://HowardLiYH.github.io/learning-allocation/#video) · [Download the lightweight inspection package](https://HowardLiYH.github.io/learning-allocation/downloads/learning-allocation-lightweight.zip) (about 530 KiB; no dataset or GPU needed). The video includes English captions, a transcript and downloadable slides; narration is synthetic.

## The question

**When does modular capacity become useful learning and retained capability?**

A network can contain many experts and activate only a few for each prediction. That does not tell us which experts actually learn, whether their knowledge is reused, or what survives when old tasks return. This study follows those distinctions through controlled synthetic experiments, composed and shared-expert architectures, learned routing, and an independent real-image validation on CLEAR.

We measure seven separate objects: **capacity · activation · update eligibility · actual change · competence · reuse · retention**. The contribution is an empirical account with conditional positive findings, negative results and explicit resource contracts.

## What we found

| Setting | Supported finding | Main evidence |
|---|---|---|
| Fine-grained and shared experts | Modest synthetic prediction gains and useful shared contributions occurred, but no full overall-benefit criterion passed. | [Architecture study — 288 trajectories](research/adaptive_modular_gause_stage7a_execution/REPORT.md) |
| Learned sparse routing | Two of four experts were active per input, yet **96.1%** were eligible per minibatch on average under A-GEM. No qualified overall advantage was established. Eligibility alone does not measure damage. | [Routing study — 384 trajectories](research/adaptive_modular_gause_stage7b_execution/REPORT.md) |
| Independent CLEAR validation | Small statistically detectable prediction gains over two internal controls failed the practical and retention requirements. The fine-grained candidate lost prediction to the monolith and all five external baselines in every reporting order under both update rules. | [CLEAR study — 408 trajectories](research/adaptive_modular_gause_stage9a_resolution/REPORT.md) |
| Actual learning allocation on CLEAR | The fine-grained candidate updated only modules 0/1; modules 2/3 never changed. The selector-matched whole-expert control trained only its first expert. Adaptive learning across multiple paths was not demonstrated. | [Allocation audit](research/adaptive_modular_gause_stage9a_resolution/analysis/allocation.json) |

The synthetic routing and CLEAR allocation results are **distinct observations**, not a matched causal comparison. Cold start, EMA selection, switching costs and lack of exploration have not been causally isolated as the reason for CLEAR's single-path training. Most of the small C/F prediction difference is descriptively associated with first-observation serving packets. [Interpretation and limitations](research/adaptive_modular_gause_stage9b/CRITICAL_ASSESSMENT.md)

<details>
<summary><strong>The independent validation, in numbers</strong></summary>

CLEAR used 17 configurations, 12 stream orders and two paired initializations: 408 reporting trajectories, 16 primary tests and 3,840 retention guards. These are repeated orders on one fixed dataset, not 12 independent datasets.

The fine-grained candidate C improved prediction error over selector-matched F by only **0.043 percentage points (SGD)** and **0.056 points (A-GEM)**. The prospective target was a two-point gain; both comparisons also failed retention guards. C's improvements over nonempty-matching E were 0.665/0.638 points and likewise failed the practical and retention criteria.

[All contrasts and uncertainty](research/adaptive_modular_gause_stage9a_resolution/analysis/statistics.json) · [All configurations](research/adaptive_modular_gause_stage9a_resolution/analysis/configuration_summary.csv) · [Resource accounting](research/adaptive_modular_gause_stage9a_resolution/RESOURCES.md)

</details>

## Read the research

[Academic project page](https://HowardLiYH.github.io/learning-allocation/) · [Research brief](paper/learning-allocation/output/pdf/learning-allocation-brief.pdf) · [Lightweight saved-summary verification](lightweight/README.md) · [Presentation and publication record](docs/project-page/README.md)

| Start with | What it contains |
|---|---|
| [Manuscript PDF](paper/learning-allocation/output/pdf/learning-allocation-paper.pdf) | 13-page editorial revision 2, authored by Yuhao Li; complete CLEAR tables retained |
| [Editable manuscript and figures](paper/learning-allocation/README.md) | Portable build, exact traceability and preserved original manuscript |
| [Claim-to-evidence matrix](research/adaptive_modular_gause_stage9b/CLAIM_EVIDENCE.md) | 22 claim groups pinned to exact sources, conditions and limitations |
| [Related work](research/adaptive_modular_gause_stage9b/RELATED_WORK_VERIFICATION.md) | 16 primary sources; architectural inspiration and novelty boundaries |
| [Critical assessment](research/adaptive_modular_gause_stage9b/CRITICAL_ASSESSMENT.md) | Internal adversarial review and publication suitability; not external peer review |
| [Complete study index](research/README.md) | Reports, protocols, results and verification across the full program |

The architecture work adapts fine segmentation and dedicated sharing from **DeepSeekMoE**, sparse computation from **Sparsely-Gated MoE**, multiple-expert composition from **Mixtral**, and utilization considerations from **Switch Transformer**. These are established architectural principles; this project does not reproduce their LLMs or claim to invent those mechanisms.

## Repository map

```text
README.md               Research overview and current findings
REPRODUCIBILITY.md       Choose a study and its frozen environment
assets/learning-allocation/
                        Current visual identity
research/               Complete experimental archive and study index
  adaptive_modular_gause_stage9b/
                        Current manuscript and claim audit
  adaptive_modular_gause_stage9a_resolution/
                        Completed independent CLEAR validation
paper/                  Paper guide; original GAUSE PDFs remain historical
docs/                   Reading guide, repository map and provenance
src/ · experiments/     Historical GAUSE implementations and pipelines
mechlab/                Original mechanism-audit framework
```

[Detailed repository guide](docs/REPOSITORY_GUIDE.md) · [Presentation changes and preservation](docs/presentation/README.md)

The research directories retain their original names because protocols, imports and source locks refer to them. New navigation distinguishes current conclusions from historical claims without moving the underlying evidence.

## Reproduce and verify

Start with the [reproduction guide](REPRODUCIBILITY.md). Each study has its own environment, data and resource contract; the legacy root installation files are not a universal setup for the later work. Read-only evidence checks and document builds are distinguished from commands that train learners.

The final scientific snapshot is [`c030fd1`](https://github.com/HowardLiYH/learning-allocation/tree/c030fd1febe69e87e31d3a85cf92a84981189884); the completed manuscript package is [`c0b89ad`](https://github.com/HowardLiYH/learning-allocation/tree/c0b89ad685f168218290ad292a7917e042325b90). Verify historical full-snapshot hashes in their pinned checkout. Presentation changes do not rewrite those hashes.

## Historical GAUSE

GAUSE began as a competition-and-affinity method. Later null models, memory-matched controls and neural comparisons required substantial qualification of its original claims. The original M1–M6 proposal ended before every mechanism was comprehensively investigated. Historical real-data experiments, later synthetic neural studies and CLEAR validation are separate evidence sources.

[Original reassessment](research/final_reassessment/REPORT.md) · [Mathematical counterexamples](research/final_reassessment/MATHEMATICS.md) · [Historical manuscripts](paper/README.md#historical-gause-materials) · [Versioned documentation archive](docs/archive/README.md)

## Citation and credits

Use [CITATION.cff](CITATION.cff) and identify the particular report and commit used. The manuscript remains a technical-report draft, with no claimed venue acceptance, DOI or arXiv identifier.

Code and original presentation assets use the [MIT license](LICENSE); external datasets retain their own licenses. The academic presentation takes inspiration from [Eliahu Horwitz's Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template): paper-first navigation, a visual overview, findings and reproducibility links. Its code and assets are not copied here.

The academic project page adapts [Eliahu Horwitz’s template](https://github.com/eliahuhorwitz/Academic-project-page-template), with attribution and a CC BY-SA 4.0 website license. Research materials retain their existing license; see [website notices](site/THIRD_PARTY_NOTICES.md).
