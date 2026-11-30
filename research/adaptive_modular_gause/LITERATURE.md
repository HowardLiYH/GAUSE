# Literature-to-architecture map

This consolidates the earlier literature review and the references in the user directive. It distinguishes established methods, architectural inspiration and unresolved prior-art comparisons. It is not a claim that all named systems have been independently reproduced. Recent works have different access/review status; a method-level novelty claim would require a fuller direct comparison than this implementation study provides.

## Immediate methodological foundations

| Paper | Mechanism and relevance | What Stage 2 adopts / does not establish |
|---|---|---|
| [On Tiny Episodic Memories in Continual Learning](https://arxiv.org/abs/1902.10486) | Joint learning from current and stored examples is a strong simple continual-learning baseline | Adopt current-plus-history learning with explicitly fixed weights and a causal bounded FIFO. The particular task-recipient eligibility rule is our experimental contract, not a reproduction of every paper setting |
| [Efficient Lifelong Learning with A-GEM](https://arxiv.org/abs/1812.00420) | Project a conflicting current gradient using one aggregate episodic-memory gradient | Adopt the halfspace projection; derive/test it directly. Do not claim per-task or finite-step no-forgetting guarantees |
| [Gradient Episodic Memory](https://proceedings.neurips.cc/paper_files/paper/2017/file/f87522788a2be2d171666752f97ddebb-Paper.pdf) | Multiple historical task constraints make protection more explicit but increase optimization work | Motivates distinguishing aggregate from individual constraints. Full GEM is not an extra Stage 2 arm |
| [Dark Experience Replay](https://arxiv.org/abs/2004.07211) | Stored output targets constrain representational/functional drift; DER++ also uses labels | A useful later comparison if output preservation is motivated. Stage 2 stores observed regression labels, not historical logits or extra teacher targets |

The first two methods are the direct implementation foundations. Their success elsewhere does not imply success in this benchmark. The resource model counts their additional computation instead of labeling it free.

## Primary architecture references

| Reference | Architectural lesson | Limitation and intended use |
|---|---|---|
| [Theory on Mixture-of-Experts in Continual Learning](https://arxiv.org/abs/2406.16437) | Router stabilization can matter as expert specialization develops; analysis separates routing and expert behavior | Theoretical conclusions depend on the paper's task structure/model assumptions. They are not a guarantee for arbitrary neural GAUSE dynamics |
| [SAME](https://proceedings.mlr.press/v306/xie26v.html) | Treat router stability and expert adaptation as distinct intervention points; the earlier review examined covariance-based stabilization/preconditioning | Multimodal instruction tuning differs from this small fixed-capacity regression setting. No such preconditioner or new router is added here |
| [GRAPA](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Parameter-efficient_Continual_Learning_for_Enhancing_Plasticity_without_Forgetting_under_Limited_CVPR_2026_paper.pdf) | Separate retained parameters, reusable knowledge and trainable capacity rather than treating every parameter as equally available | Freezing, pruning and task-level training/search have distinct capacity and compute costs. Its procedure is not equivalent to a single online gradient step |
| [CaRE](https://proceedings.mlr.press/v306/lou26c.html) | Hierarchical routing can organize very many learned tasks | Its expanding expert/router setting does not establish performance under our fixed total parameter budget; no bi-level router is implemented |
| [MoRAM](https://arxiv.org/abs/2506.21035) | Fine-grained associative components can separate reuse from learning new content | Incremental atoms and pruning are not automatically a bounded-storage guarantee. This is later architecture inspiration, not a Stage 2 baseline |
| [CARE-MoE](https://www.mdpi.com/2227-7390/14/19/3557) | Routing conflicts can deserve their own treatment | Router conflict handling must not be described as proof that expert weight updates protect all historical knowledge. Keep the locus of each intervention explicit |
| [Loss of Plasticity in Deep Continual Learning](https://www.nature.com/articles/s41586-024-07711-7) | Long training can reduce capacity to learn; selective renewal is a candidate response | Demonstrate the relevant plasticity failure before adding renewal. Rare present use is not evidence that an expert is globally dispensable |

## Additional architectural comparisons

| Reference | Useful distinction | Status in this project |
|---|---|---|
| [PRISM](https://arxiv.org/abs/2605.01061) | Expert-specific interference protection is close prior art to combining routing and protected learning | A recent federated/multimodal proposal, not a basis for claiming that routing plus projection is novel. Its guarantees/settings require separate scrutiny |
| [SEED: Divide and not forget](https://arxiv.org/abs/2401.10191) | Selectively train one expert using distributional compatibility while retaining collective inference | The primary abstract describes class Gaussian representations and expert selection. Strong conceptual prior art for selective updates; not implemented or equated with current-label matching |
| [CP-MoE](https://arxiv.org/abs/2605.20247) | Representational compatibility, transient adaptation and parameter protection can serve different roles | Temporary expert/probe training costs count even if components are later discarded. Such training is explicitly outside Stage 2 |
| [TRGP](https://arxiv.org/abs/2202.02931) | Protect old subspaces while reusing related knowledge through learned scaling | The primary abstract specifies task-correlation selection and scaled frozen-weight reuse. Additional scaling parameters/subspaces differ from our A-GEM halfspace |
| [HAT](https://arxiv.org/abs/1801.01423) | Learned task masks can isolate parameters and expose capacity allocation | Useful future contrast to gradient protection. Masks, task information and occupied capacity must be counted; no HAT arm is added now |
| [UPGD](https://arxiv.org/abs/2404.00781) | Utility can govern both protection of useful units and perturbation of less useful units | The primary abstract supports the stability/plasticity distinction. No perturbation, unit-reset or utility allocator is authorized here |
| [CLS-ER](https://arxiv.org/abs/2201.12604) | Working, stable and plastic learning states need not be the same object | Its dual semantic memories and episodic memory motivate role separation. Stored teacher/model states are real resources, not free extra capacity |
| [SEMA](https://arxiv.org/abs/2403.18886) | Representation descriptors can decide whether to reuse or expand adapters under shift | Self-expansion is not fixed total capacity. Novelty-triggered expansion and its learned router remain outside the present study |
| [Predicting Plasticity in Deep Continual Learning](https://arxiv.org/abs/2605.09044) | Learning readiness is task dependent; static rank alone can be misleading | The earlier review distinguishes gradient strength/reliability from sustained trainability. Our norms/alignment are diagnostics, not an implementation of that readiness estimator |
| [Benchmarking World Models for Continual Learning on Compositional Tasks](https://arxiv.org/abs/2609.22055) | Reusable dynamics components offer a plausible downstream application | The earlier review identified expansion and pretrained-representation assumptions. Regression retention is not evidence of closed-loop control value |

SEED, TRGP, UPGD, CLS-ER and SEMA abstracts were checked against their primary arXiv records while consolidating this document. The table limits those summaries to supported high-level mechanisms; it does not pretend a new full implementation audit of each paper was performed during Stage 2.

## Other foundations and explicit deferred reading

- [EWC](https://arxiv.org/abs/1612.00796) protects parameter changes through estimated importance. [GPM](https://arxiv.org/abs/2103.09762) and [InfLoRA](https://arxiv.org/abs/2404.00228) motivate subspace-aware protection; restrictions on directions and extra bases/low-rank parameters require separate accounting.
- [TAG](https://proceedings.neurips.cc/paper/2021/file/e77910ebb93b511588557806310f78f1-Paper.pdf), [MNTDP](https://arxiv.org/abs/2012.12631) and [Local Module Composition](https://proceedings.neurips.cc/paper_files/paper/2021/hash/fe5e7cb609bdbe6d62449d61849c38b0-Abstract.html) provide prior art for task relations, transfer and modular composition. Neither specialization nor routing-plus-reuse should be claimed new in isolation.
- [PackNet](https://arxiv.org/abs/1711.05769) motivates a finite parameter-allocation ledger, including occupied/frozen capacity. [To Retain or to Adapt?](https://arxiv.org/abs/2607.05609) motivates making assumptions about future task relevance explicit rather than treating all past knowledge as equally permanent.
- [Interference-Aware Continual Vision–Language Learning via Instance-Level Expert Routing](https://link.springer.com/chapter/10.1007/978-3-032-37450-9_37) is especially close in theme. The previous review had only limited accessible material; a complete method-level comparison remains unresolved. Do not claim novelty over this work from an abstract or title. It is not needed to implement the established replay/A-GEM baselines, but it is needed before a future routing-novelty claim.
- The directive also names OGD, Which Tasks Should Be Learned Together?, LoDA, PLATE, Continual Learning through Control Minimization, stochastic rising bandits, graph-triggered bandits and fixed-share algorithms. These remain a reading queue for their relevant later stages. Ambiguous short method names are not assigned invented citations here. No mechanism or novelty claim in Stage 2 depends on an unverified interpretation of them.

## What could eventually be a research contribution?

The question of allocating **retention obligations** across a fixed population is more specific than generic expert routing. A possible contribution would require a precise objective, uncertainty-aware capability and causal retrievability requirements, counterexamples, and strong fixed-obligation/matching controls. None is established by merely combining published mechanisms or giving them a new architecture name.

For now, the contribution is an auditable mechanism comparison: fixed historical allocators, equal model/memory allowances, controlled acquisition, explicit update interventions and independent capability/serving diagnostics. Publication readiness depends on the evidence, not on the presence of modern references.
