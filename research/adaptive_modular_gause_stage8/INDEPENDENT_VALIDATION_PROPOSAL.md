# Proposed independent validation — CLEAR temporal recurrence

**Design v1, awaiting separate review and approval. Not executed or implemented.** This is one fixed comparison on a different data-generating problem, not Stage 7C or an extension of the learned-router search. The proposal is concrete enough to review; source/data intake and baseline fidelity remain gates that must be resolved before reporting. No empirical runtime estimate is available yet.

## Question and benchmark choice

Test whether C's fine-grained composition gives useful prediction and old-version retention relative to F and E, and whether it is competitive with monolithic replay methods under a fixed learning-state budget. Measure exposure and interference descriptively; this design does not isolate their causal effects by intervening on them.

Use the **2022 `clear10` release**, with its official training/test separation and `moco_b0` frozen features. CLEAR supplies real temporal visual distributions, unlike our synthetic reusable-function generator. The authors document a frozen ResNet-50 feature extractor trained on unlabeled bucket 0. Our expected manifest has ten labeled time buckets, 11 output classes including background and 2,048-dimensional features. Those dimensions and the actual feature availability must be verified at intake; they are not certified from a downloaded dataset in Stage 8. [Dataset](https://clear-benchmark.github.io/) · [author feature documentation](https://linzhiqiu.gitbook.io/the-clear-benchmark/documentation/download-clear-10-clear-100).

Natural temporal shift makes this useful without constructing hidden components to suit C. Frozen features limit CPU cost but remove backbone representation forgetting, potentially making strong monolithic methods very effective. That is an acceptable outcome. This is head-level continual learning, not a claim about end-to-end image learning or original CLEAR leaderboard performance. The delayed-revisit schedule below is explicitly our protocol extension. [Official evaluation differs](https://linzhiqiu.gitbook.io/the-clear-benchmark/introduction/evaluation-protocol-on-clear).

## Data intake and splits

Before any model fitting, a read-only intake must record release URL, archive SHA-256, feature extractor hash/provenance, class names, feature dimension/dtype, image IDs, bucket counts and official split membership. Verify that the features exist for both splits, were extracted with the documented bucket-0-only encoder, and contain no test-label-dependent preprocessing. Verify disjoint official train/test IDs and available duplicate/photographer groups. A leak, unavailable features, incompatible release or missing class causes a stop for review; do not silently substitute ImageNet/CLIP, extract features on a GPU, change classes, or repair splits after looking at outcomes.

Reserve 20% of official training IDs in **buckets 1 and 2 only** for development, by a fixed SHA-256 ordering within bucket/class, grouping duplicate IDs and available source groups together. Split this development subset 80:20 into development fitting/evaluation using a second fixed hash salt. No official test labels/results are used in development. All remaining official training IDs form the reporting stream. All official test IDs remain evaluator-only. A final intake manifest resolves exact counts and is published before training; if grouping prevents nonempty classes or the declared proportions within reasonable rounding, stop for review.

Within each reporting bucket, split its training IDs into two disjoint, approximately equal, class-stratified halves `a` and `b` by a third fixed hash. Split assignment is fixed across runs. Each training image is revealed **once**, in its assigned half; replay is permitted only from the bounded memory. This avoids relabeling duplicate presentations as fresh recurrence data. Group duplicates stay together; no official test item is moved into training.

Apply per-input L2 normalization to the 2,048 feature coordinates, multiplied by √2048; map a zero vector to zero. Append a ten-dimensional observed-bucket one-hot. No fitted normalization statistics, future feature summaries, augmentation, class masks at inference, or hidden task-family labels are provided. Bucket IDs/timestamps and observed episode boundaries are public metadata supplied equally to all methods. This tests context-aware CL, not autonomous context discovery.

## Fixed recurrence schedule

Use this twenty-episode schedule, shared by every arm:

`1a, 2a, 3a, 4a, 1b, 5a, 2b, 6a, 3b, 7a, 4b, 8a, 5b, 9a, 6b, 10a, 7b, 8b, 9b, 10b`.

First visits retain chronology; a return uses disjoint examples from the same historical bucket. The first seven returns follow three newer first visits; the final three drain the remaining return queue, so their delay differs. Report that limitation, and do not call the schedule an untouched natural deployment chronology. Learners receive only the current metadata, never the future schedule. All eleven class logits compete at every prediction. Bucket labels are not class labels or latent-component annotations.

Create twelve independent within-half stream permutations, paired across methods, and two paired initializations per permutation: seeds `811001–811012` and `819001/819002`, subject to a pre-use collision audit against existing manifests. These are **twelve order randomizations of one fixed dataset**, not twelve independent environments. Do not optimize the schedule, half split, recurrence lag or seeds after results.

## Candidate architecture contract

Let z∈R²⁰⁵⁸ be the feature/context vector. A width-h module has W∈Rʰˣ²⁰⁵⁸, b∈Rʰ and V∈R¹¹ˣʰ, with logits f(z)=V tanh(Wz+b). There is no output bias or learned scaling. Each hidden unit has 2058+1+11=**2070 parameters**.

| ID | Fixed predictor | Trainable parameters | Complete paths |
|---|---|---:|---:|
| A | Width 32, output gain 1/√2 | 66,240 | 1 |
| B | Two width-16 experts, balanced matching | 66,240 | 2 |
| E | Two width-16 experts, nonempty matching | 66,240 | 2 |
| F | Two width-16 experts, local EMA selection | 66,240 | 2 |
| C | Four width-8 experts, add the selected pair's logits | 66,240 | 6 |
| H | Four width-7 experts, same pair composition/selector | 57,960 | 6 |

Cross these six with **SGD and A-GEM**: twelve core configurations. No learned gates, mandatory shared experts or extra heads. The increase from 448 to 66,240 parameters is the declared dimensional adaptation, not an unchanged historical capacity claim. Balanced/nonempty matching must also adapt from four to ten possible contexts.

Couple initialization with one 32-unit master draw: W entries N(0,1/2058), b=0, V entries N(0,1/16), with independent entries. B/E/F take units 1–16 and 17–32. C splits these into four consecutive blocks of eight, so its first pair equals the first whole expert initially. A takes all units with the fixed output gain. H takes the first seven units of each block and multiplies their V columns by √(8/7); H is variance-scaled, not function-identical. Report both coupled and unmatched aspects. Every core arm uses route 0 for learning for the first **32 minibatches**; intake must establish that these lie within 1a. Primary predictions exclude this common acquisition prefix. The models are not pretrained on reporting examples outside those counted updates.

Serving chooses the minimum pre-feedback EMA loss, with deterministic seeded ties. On the first observation of a context, every route receives prior EMA `log(11)`; no future context evidence is prefilled. After the current prediction, score all complete paths on the **same current labeled minibatch** using mean cross-entropy, update the current context's EMA at rate .2, then select its learning path with switch cost .1. This replaces the calibration's separate quality batch; it is an explicit observation-contract adaptation shared by all arms. No extra labels score routes. Count all path-scoring work, including shared forward caches.

For F/C/H, minimize current-context EMA plus .1 for changing the previous learning path. Prefer the incumbent at exact ties, otherwise the lowest path ID. For B/E, minimize the average current EMA plus .1 times the fraction of changed assignments over **observed contexts only**. B permits expert context-count difference at most one; E requires both nonempty once at least two contexts have been observed. With one observed context both permit either expert. Keep the incumbent whole map if tied, otherwise lexicographic order. Enumerate all 2^K maps for K observed contexts, count that work and never use future task-family information. Serving remains local minimum EMA for all expert systems.

Use batch size 16, with the final short batch kept and gradients divided by its actual size. One committed joint step per incoming batch, no momentum/weight decay, global direction norm clipping at 10. Only the learning-path blocks can change. Compute gradients through **the complete composed logits**, not independently fitted module targets.

A-GEM uses at most 16 replay records whose contexts differ from the current one and whose finalized historical paths overlap eligible blocks. Finalize each context's path on an observed episode change using its last-50-learning-route majority, resolving ties by most recent occurrence; no evaluator boundary may change state. Replay evaluates the stored complete historical path with current weights, restricts derivatives to currently eligible blocks, aggregates by actual replay count, projects the current gradient if necessary, then clips and commits once. Global reservoir sampling below can leave a context without records: report coverage and skip nonexistent constraints honestly. No GEM extension, responsibility transfer or extra audit samples.

## External baselines: four additional configurations

All use A's architecture, same feature/context input, capacity, one-pass stream and persistent-state ceiling. They are evaluated as complete learning packages, not modifications of C. Total: **16 configurations ×12 orders ×2 initializations =384 reporting trajectories**.

| Baseline | Implementation contract | Fixed choices and checks |
|---|---|---|
| ER | Standard current-plus-reservoir cross-entropy | Half current mean loss plus half replay mean loss, up to 16 replay records. With empty memory use current loss only. |
| DER++ | Adapt the [official Mammoth objective](https://github.com/aimagelab/mammoth/blob/master/models/derpp.py) | Current CE + .1 stored-logit MSE + .5 replay CE; two independent draws of at most 8 records each, totaling at most 16 replay accesses. Stored logits come from prediction before the insertion example's update. This bounded replay adaptation must be disclosed. |
| ER-ACE | [Published asymmetric loss](https://arxiv.org/abs/2104.05025), checked against [Mammoth](https://github.com/aimagelab/mammoth/blob/master/models/er_ace.py) | Current masked CE plus replay unmasked CE, at most 16 replay records; no optional normalized classifier or later “tricks.” All-class inference. Repeated-class domain shift differs from its original class-incremental motivation. |
| PVBF-D | The **published PVBF without D-CWR** baseline, Algorithm 1 and §§3.2–3.4 of the [paper](https://arxiv.org/html/2502.17794v1) | ParamCC/E&C with ACE; fixed α=.5, β=2; no classifier-copy consolidation. Use episode boundaries as its public task boundaries, including returns. This published ablation is selected before outcomes; do not choose full versus reduced PVBF after seeing results. |

For PVBF-D, audit the exact equations, zero-denominator convention, persistent correlation/reference state and boundary behavior before fitting. No verified author code was located in this review. An independently checked paper reimplementation is required; if material ambiguity remains, **stop for review**, not replace it with an invented variant or drop the contemporary baseline. For ER-ACE and DER++, freeze complete official source commits plus the explicit adapter diff, and verify losses/gradients on hand-computed fixtures before reporting. The fetched entry-file hashes are recorded in the source register; they are not a full dependency lock.

SEED/LMC are close conceptual prior art but their full-task selection/structural adaptation differ from this single-pass fixed-inventory design. The present scope does not claim superiority over them. Adding a substantially changed imitation as a supposedly faithful baseline would obscure that limit. No LLM/LoRA-MoE benchmark or large frozen-language-model baseline is justified for this head-only task.

## Fixed resources and computation

Use float32 learner state. A/B/E/F/C and all external baseline weights occupy **264,960 bytes**; H occupies **231,840 bytes**. Each method has the same additional **2,097,152-byte evidence/optimizer/manager ceiling**. All examples, stored logits, old-weight copies, importance/correlation arrays, reservoir counters, context/route tables and RNG state count there. Unused allowance cannot buy additional replay records or extra labels.

A common global reservoir holds at most **120 records**, each reserving 8,192 bytes for 2,048 float32 features and 64 bytes for label, bucket, historical metadata, ID, insertion clock and eleven float32 logits: **990,720 bytes**. Thus **1,106,432 bytes** remain for other persistent state. Record allocation is identical even when a method does not use logits. Insert each current example once after its committed step, using standard reservoir replacement and a shared time-indexed random tape. Retrieval may differ by method, but no arm can read more than 16 stored records per incoming batch. Empty/short buffers use their available count without manufacturing fresh examples. Exact sample identities and all repeated accesses are logged.

Total persistent numeric ceiling for a full-width model is **2,362,112 bytes**. Fixed initialization draws do not remain as free recoverable weight copies. Scratch has a separate **8 MiB** measured ceiling; transient model/gradient copies count there. Report process RSS separately, including Python/tensor runtime and native workspaces, and enforce **2 GiB process RSS** during preflight/reporting. Evaluation artifacts and the read-only input feature store are external storage, inaccessible to the learner except through the current packet and its bounded buffer. Preloading future data into learner memory is prohibited.

Count forward examples, complete-path scores, hidden-unit work, backward examples, replay accesses, assignment enumeration, projections, actual changed blocks, joint steps, CPU and wall time. Report learner-only and complete diagnostic costs separately. Equal parameters and byte ceilings do **not** establish equal FLOPs or equal actual consumption. A common ceiling permits methods to use different quantities below it; actual usage remains a result.

The frozen encoder is a large shared upstream model, not free capacity. Record its exact parameter count/hash, stored feature bytes, and whether extraction/pretraining costs are measured or inherited/unavailable. The proposed budget concerns **online head learning**. Do not claim the entire vision system has only 66,240 parameters or that pretraining cost is zero. No new feature extraction is silently included in this proposal.

Proposed future total ceiling: **28,800 CPU seconds (8 CPU-hours)**, one numerical thread, at most two workers, no paid cloud or GPU. This is a proposed new budget, not reuse of Stage 7B's ledger. It includes intake computations, development, failures, verification, preflight, reporting, diagnostics and analysis. Reserve 3,600 CPU seconds for final analysis/verification; development may consume at most 4,800 CPU seconds. Measure all sixteen configurations on a complete development-only surrogate schedule before reporting. The conservative gate is:

`charged_to_date + 2 * 384 * slowest_full_preflight_CPU + 3600 <= 28800`.

Preflight uses repeated development **indices** to match reporting packet counts and diagnostics without training on reporting data; its accuracy is never reported as validation. Stage 8 did not run this gate. If it fails, or source/state checks fail, stop for review without reducing arms, observations, probes or repetitions. Reserve enforcement must also stop an unexpectedly expensive reporting job and preserve the incomplete study as incomplete, not selective completed-run evidence.

## Development, freeze and verification

Only development examples from buckets 1/2 may inform tuning. Use development order seeds `801001/801002` and initializations `809001/809002`. Evaluate a fixed two-context sequence `1a,2a,1b,2b` on disjoint development fitting halves and held-out development evaluation. No reporting metrics or official test outputs are visible before the freeze.

The only tunable quantity is learning rate in **{.01,.03,.1}**. Run the same three values for all twelve core configurations and four baselines on the four paired development repetitions: **192 short development trajectories**. Select one common core learning rate by minimizing the equally weighted mean of per-configuration development scores, preventing a C-only rate advantage. Each external baseline may select its own rate from the same grid. Score = mean current-episode held-out classification error plus mean first-context error before recurrence, equal weights; break ties toward smaller rate. Fixed coefficients, EMA, capacity, schedule, loss definitions and routing are not tuned. Publish every development result, then freeze the selected rates.

Before reporting, verify gradients and complete-logit composition; inactive-block zeros; causal prediction and EMA updates; matching feasible sets; historical paths and version identities; replay sample/access budgets; baseline objectives; deterministic checkpoint continuation; parameter bytes, numeric state and scratch peaks; all-source and split hashes; statistical code against independent fixtures. These are future requirements, not Stage 8 completed tests. No architecture can be replaced based on development rankings. An implementation ambiguity or needed contract amendment returns for review **before** reporting outcomes.

## Primary outcomes, uncertainty and stopping

Primary prediction is **prequential class-balanced error**, averaged equally across the ten buckets and their present classes over both halves, excluding the common first-32-batch prefix. Each observation is predicted before its own label/update. Report cross-entropy and raw accuracy as secondary measures, not alternative success metrics.

For each bucket, retain two evaluator-only endpoints on its official test set: error **immediately before its b-return** and error **at the end of the full schedule**. These give **twenty retention endpoints**. Also report acquisition error after its a-visit, acquisition-to-return forgetting, recovery curves, and complete-path-best metrics descriptively. A worse acquisition score cannot be hidden behind a smaller forgetting increment. Evaluate all ten test buckets after every episode; these outputs never reach the learner, tuning or early stopping. Every specified probe is included in the resource gate.

For each core update rule, primary C contrasts are against **F, E and A** under that same rule, and against **ER, DER++, ER-ACE and PVBF-D**. Thus **14 prediction tests** comprise one Holm family. B/H remain essential descriptive controls with all endpoints; no post-hoc significance selection. Average the two initializations within each order, then use the twelve paired order-level differences in percentage points. Use two-sided paired t tests, ordinary 95% t intervals (df=11), and Holm-adjusted p-values; report all differences including harmful ones. Also display conservative Bonferroni simultaneous intervals. These intervals describe order randomization **conditional on this fixed dataset and these two initialization draws**. Test examples, endpoints, minibatches and seeds are not independent datasets. They do not quantify population-level uncertainty across real-world corpora.

A contrast qualifies only if all conditions hold: mean error reduction **at least 2 percentage points**, ordinary interval entirely below zero, Holm p<.05, improvement in at least **8/12 orders**, and **all twenty retention guards in all twelve orders**. A guard permits candidate test error at most **2 percentage points above its reference** at that endpoint, after paired-initialization averaging. These are fixed practical tolerances, not a theorem of statistical noninferiority. The 2-point thresholds are proposed decision preferences, not values estimated from CLEAR outcomes. There are **14×20×12=3,360 operational guard rows**. Report the worst harm and each failing bucket; do not erase small subgroup losses with a mean. No retention-led alternative criterion is added after results.

A segmentation claim requires C/F to qualify under at least one rule, explicitly naming that rule, with the other fully reported. A practical package claim requires the same C/rule to qualify against **E, A and all four external baselines**, not merely the weakest comparator. There is no pooled SGD/A-GEM win. Positive contributions, sparse activation or an oracle metric cannot substitute for this criterion.

Log per-example activation, batch opportunities, actual changes/norms, replay exposure, route switches, complete-path removal contribution and retained-function change. Use fixed evaluator snapshots after episodes; any gradient diagnostic uses evaluator-only test samples chosen by a locked hash and never influences updates. Such associations are exploratory. They neither identify semantic components nor prove a causal exposure mechanism. No responsibility-transfer intervention is included.

Complete the matrix once if approved and gated. Preserve all failures and resource overruns. Publish the full result whether positive, mixed or negative, then stop for review. No adaptive stopping for significance, seed replacement, extra tuning, router variant, architecture migration, benchmark expansion or automatic follow-on stage is authorized by this proposal.
