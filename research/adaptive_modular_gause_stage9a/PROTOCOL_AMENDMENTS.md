# Stage 9A.1 — approved prospective amendments

**Conditionally authorized; execution stopped at the data-availability gate.** The [Stage 8 proposal](../adaptive_modular_gause_stage8/INDEPENDENT_VALIDATION_PROPOSAL.md) remains the base contract. The [Stage 9A approval](USER_APPROVAL.md) and amendments here take precedence. No model has been fit, no learning rate selected and no reporting outcome opened. This document records the bounded amendments even though the data prerequisite failed.

## Fixed scope and matrix

Retain the 2022 CLEAR-10 release, official train/test membership, bucket-0 MoCo features, 2,048 feature coordinates plus ten public context coordinates, class space, half splits and twenty-episode delayed-recurrence schedule. Retain C as a candidate, not a validated superior algorithm. No D, G or new architecture branch is included. The learned-router exposure finding from Stage 7B remains synthetic evidence and is not independently tested here.

A/B/C/E/F/H × SGD/A-GEM give twelve core configurations. ER, DER++, ER-ACE and PVBF-D remain. Add **linear ER** with W∈R¹¹ˣ²⁰⁵⁸, b∈R¹¹ and logits Wz+b: 11×2058+11=**22,649 parameters**, **90,596 float32 bytes**. It uses the same ER objective, input/context information, one prediction before feedback, reservoir, replay-access and one-joint-update limits. Its lower parameter count buys no extra evidence, memory or learning steps. It has no A monolith output gain.

The linear classifier will use W entries N(0,1/2058), b=0 and its own deterministic stream derived from the same initialization seed; its function is not coupled exactly to a nonlinear head. This is a specified initialization choice, not a tuned variant. The same learning-rate grid {.01,.03,.1}, four paired development repetitions and per-external-baseline selection procedure apply. All other fixed hyperparameters remain unchanged.

- **17 configurations ×12 order randomizations ×2 initializations =408 reporting trajectories.**
- **17 configurations ×3 learning rates ×2 development orders ×2 development initializations =204 development trajectories.**
- For each of C/SGD and C/A-GEM, compare against F/E/A under its own rule and against ER, DER++, ER-ACE, PVBF-D and linear ER: **16 primary tests** in one Holm family.
- **16 contrasts ×20 endpoints ×12 orders =3,840 guard rows** after averaging the two initializations.

[Explicit configurations and contrasts](configs/matrix.json) · [resource metadata](configs/approved_contract.json) · [aggregation fixtures](configs/evaluation_fixtures.json). B/H remain descriptive controls; no post-hoc primary contrasts or changes to architecture selection.

## Exact prediction aggregation

Let o be one stream order, j one initialization, b∈{1,…,10} a bucket, h∈{a,b} its first/return half, and c∈{0,…,10} a class. The letter h's second value names the return half and is unrelated to the bucket index. Let Iₒᵦₕ𝚌 contain the observations in that cell **after removing the first 32 incoming minibatches of the full stream**, for every configuration. The prefix is counted as training but excluded from the primary prediction outcome. Intake/split checks must establish that it lies entirely within bucket 1's first half.

For an observation i, define eᵢ=1[argmaxₖ logitᵢₖ≠yᵢ], using the served prediction fixed before the observation's label/update and lowest class index for exact argmax ties. First average examples **within a class and half**:

$$E_{o,j,b,h,c}=\frac{1}{|I_{o,b,h,c}|}\sum_{i\in I_{o,b,h,c}}e_i.$$

Then give each class, half and bucket equal weight:

$$P_{o,j}=\frac1{10}\sum_{b=1}^{10}\frac12\sum_{h\in\{a,b\}}\frac1{11}\sum_{c=0}^{10}E_{o,j,b,h,c}.$$

Thus a larger half or class receives no extra weight. This resolves the base proposal's previously abbreviated “over both halves” wording. An empty cell is an intake/order-fixture failure, not permission to remove a class, replace a seed or alter the denominator. Cell membership depends on the locked permutation but never on prediction outcomes. Do not change the schedule or stratification to repair a performance result.

Report ordinary example-weighted accuracy and ordinary mean cross-entropy separately, using the same prefix exclusion. They cannot replace the primary class-balanced outcome. Store class/half/bucket numerators and denominators so all aggregates can be reconstructed.

## Exact retention aggregation and inference

For each bucket b and endpoint k (immediately before its return, or final), let Tᵦ𝚌 be its official test examples in class c. The primary retained error is

$$R_{o,j,b,k}=\frac1{11}\sum_{c=0}^{10}\frac1{|T_{b,c}|}\sum_{i\in T_{b,c}}1[\hat y_{o,j,b,k,i}\ne y_i].$$

Evaluate with causal serving state, never an evaluator-selected best path. The ten buckets give twenty endpoints. Bucket 0's additional released test examples are outside the approved ten-bucket problem and are not added. Acquisition, forgetting, recovery, best complete paths, ordinary accuracy and cross-entropy remain separate diagnostics. No test outputs may influence development or model state.

Average j=1,2 within each order first. For candidate C and reference r, form dₒ=100(averageⱼPᶜₒⱼ−averageⱼPʳₒⱼ), in **percentage points**, not relative percent. Use twelve paired order-level differences, two-sided t tests, ordinary 95% intervals with df=11, all-sixteen Holm correction, and conservative Bonferroni simultaneous intervals. These are conditional order-randomization inferences on one fixed dataset and two fixed initialization draws, not twelve independent datasets.

A qualifying prediction comparison requires mean d≤−2 points, an ordinary upper interval below zero, Holm p<.05, at least eight orders with d<0, and all retention guards. For every order/bucket/endpoint, the guard is 100(averageⱼRᶜ−averageⱼRʳ)≤2 points. Report all 3,840 rows, harms and failure magnitudes. The fixed harm tolerance is an operational guard, not proof of statistical noninferiority. No alternate retention-led success criterion is introduced.

A practical package claim must additionally clear linear ER, as well as E, A and the other four external baselines under the same C update rule. No pooled SGD/A-GEM victory. The separate C/F segmentation criterion and all base-proposal limitations remain.

## Faithful external baselines remain a mandatory gate

Distinguish bounded adaptations from published methods. DER++ uses its declared 8+8 replay accesses and stored pre-update logits. ER-ACE must explicitly document/test recurrent classes, subset-only minibatches, its seen-class state, current-loss mask, first-episode behavior and full-class inference. Do not assume a class-incremental port is correct for temporal recurrence simply because it imports.

PVBF-D is the published no-D-CWR ablation, not full PVBF. Its equations, SGD behavior, task-boundary handling and persistent correlation/reference vectors need a faithful implementation audit. No new protection variant or guessed convenient replacement is allowed. Material ambiguity stops the study. Preliminary source notes are preserved in [SOURCE_AUDIT.md](SOURCE_AUDIT.md); **these gates have not passed**.

## Resource and complete-preflight gate

Retain 28,800 CPU seconds total, the 4,800-second development cap, 3,600-second final-analysis reserve, one numerical thread and at most two workers. Keep the 2 MiB evidence/manager ceiling, 120 records, at most 16 replay accesses per incoming batch, 8 MiB learner scratch and 2 GiB process RSS. Linear ER has the same allowance, not extra records or a larger budget.

Run all **seventeen** preflight configurations on development-only features relabeled with **ten artificial context identities**, under the full recurrence schedule. Match the eventual reporting packet counts/short batches, observed-context cardinality, selector state, replay workload, full evaluator sizes, diagnostic frequency and serialization. Fake identities are solely an engineering stress test and never become validation evidence. No reporting training features or official test outcomes may be used for resource tuning.

At ten observed contexts, enumerate 2¹⁰=1,024 maps for B/E before their feasibility filter: B has binomial(10,5)=252 balanced maps; E has 1,024−2=1,022 nonempty maps. Validate these counts and the staged increase in context cardinality. Repeating two-context work at a higher packet count is insufficient. Probe/data dimensions and operation counts must be audited, not inferred only from CPU duration.

The prospective gate is:

`charged CPU + 2 × 408 × slowest complete preflight CPU + 3600 ≤ 28800`.

Every failure, intake computation, verification command and prior stage-local charge stays in the ledger. No matrix/diagnostic thinning, silent budget increase, or unapproved feature extraction. Final protocol, source/dependency locks, complete data/split manifests, selected rates and statistical analysis must be frozen before reporting. At present data availability has failed, so development, implementation preflight and conditional reporting are not activated.
