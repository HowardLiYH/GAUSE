# Stage 7A proposed execution contract — v1, approval pending

Base commit: `4de5214f23fd9ad3996d981a5a88b9809d25a837`. The [directive](USER_DIRECTIVE.md) authorizes design/publication only. The scientific decisions in this proposal are hashed in [proposal_lock.json](verification/proposal_lock.json). Implementation must await approval; after approval, implement this design and test it without another historical-allocator optimization detour.

## Question and scope

Can smaller, composable neural modules improve prediction and retained capability under a common model/evidence allowance, compared with both routing-matched whole experts and the established matching systems? Dedicated shared computation may enable reuse but may also concentrate interference. Both outcomes are plausible.

| ID | Configuration | Complete routes | Nominal active parameters | Reason to retain |
|---|---|---:|---:|---|
| A | One width-32 monolith | 1 | 448 | Dense capacity/reference computation |
| B | Two width-16 experts; preserved balanced matching | 2 | 224 | Established reference |
| C | Four width-8 modules; composed top-2 | 6 | 224 | Fine segmentation and recombination |
| D | Width-8 shared module plus three width-8 routed modules; shared + one | 3 | 224 | Mandatory shared dependency |
| E | Two width-16 experts; preserved nonempty matching | 2 | 224 | Strong flexible-allocation comparator |
| F | Two width-16 experts; same new version-indexed path selector as C/D | 2 | 224 | Separate new routing contract from segmentation |

All store 448 trainable expert weights, zero learned router/head weights and zero optimizer momentum state. Routes are complete scalar predictors, not isolated residual modules. Fixed gains and metadata are specified and counted. **Top-2 means selection of one complete pair by its composed loss; it does not mean independently ranking two single-module errors.**

Cross the six configurations with SGD/A-GEM, twelve independent environment seeds and two paired initialization seeds: 288 trajectories of 1,200 updates. All twelve configurations are required. No learned router, auxiliary balancing loss, GEM variant, affinity/EMA/replay-weight sweep, migration, module reset or new benchmark is part of this stage. [Matrix and settings](configs/proposal.json).

## Frozen benchmark and learning settings

Use the byte-preserved [Stage 5A environment](../adaptive_modular_gause_stage5a/environment.py). Input has seven Gaussian features, four observed parent indicators and one version token. Five capabilities have exact conditional means

$$
A0=h_0,\quad B=(h_0+0.5h_1)/\sqrt{1.25},\quad
C=(h_0+0.5h_2)/\sqrt{1.25},\quad
D=(h_3+h_4)/\sqrt2,\quad A1=(h_0+h_4)/\sqrt2.
$$

The generator draws five orthonormal directions in seven dimensions and sets $h_j(u)=\sin(1.5u^Td_j)/\sqrt{(1-e^{-4.5})/2}$. Target noise is independent Gaussian with standard deviation .1. This description is for reproducibility; directions, component values and capability-family relationships never enter the learner.

Visits remain **A0,B,C,D,A1,B,A0,C,D,A1,A0,B**, 100 updates each. Tokens remain A0=−1, A1=+1 and B/C/D=0 with their own parent indicators. The learner sees current inputs/context, never the schedule or future context arrivals. Keep the same random domains, batches of 16, separate quality batch split 8 scoring / 4 discovery / 4 audit, 2,048-example evaluator probes, learning rate .03, EMA new-observation weight .2, switching penalty .1, clipping norm 10 and one joint parameter commit per round.

The initial 100 updates train expert 0 for B/E/F, pair (0,1) for C/D and all hidden units for A. Serving remains causal. Primary causal MSE excludes these 100 updates; report full-trajectory MSE too. [Matched initialization and exact limits of prefix equivalence](MATHEMATICS.md).

## Learning and resources

The [architecture specification](ARCHITECTURE.md) fixes operation order, exact ties, matching versus local route costs, historical route recording and A-GEM. Both active modules receive the complete-path gradient; A-GEM can constrain the joint direction. Prediction activation alone does not authorize another module's update. Historical replay uses the stored route and current weights; its gradient is restricted to current update blocks.

The [resource contract](RESOURCES.md) retains all 115 evidence examples and repacks metadata equally for all architectures. B/E must reproduce preserved numerical learning behavior, including exact sampled IDs; checkpoint representation itself changes. The common persistent numerical payload is 3,584 model bytes plus 14,336 evidence/manager bytes. Temporary arrays, Python/library overhead, evaluator state and artifact storage are separately counted. Equal parameters/state do **not** imply equal CPU, active width or scoring work.

## Prospective seeds, checks and resource gate

The [seed audit](verification/seed_audit.json) checks candidate IDs against all tracked text at the base commit and explicitly audits historical run identities. It reads no new generated data or model performance. The chosen seeds in [proposal.json](configs/proposal.json) are fixed before implementation. The same two initializations are crossed with every environment/configuration; they are paired nuisance replicates, not 24 independent environments.

After approval, use only the previously used environment 51001 and initialization 51008 for neural tests/preflight. Pure numerical fixtures use no reporting environments. Run twelve full preflight configurations, compare the four B/E SGD/A-GEM runs with preserved references, and verify checkpoint continuations. A preliminary estimate fits the retained **7,200 CPU-second ceiling**, but modular runtime is unmeasured. Before opening reporting environments require

$$
C_{\rm charged}+2\,(288)\,c_{\rm slowest\ preflight}+1200\le7200.
$$

Charged cost includes implementation checks, parity, preflight, failed attempts and the explicit design/routine allowance. Use one worker and one numerical thread. If the gate fails, stop for a revised budget/protocol review; do not drop a strong baseline, remove diagnostics or change seeds after seeing reporting performance. The twelve-arm preflight, diagnostic schedule, temporary allocation contract and timing definition must match reporting.

## Decisions and stopping

[Evaluation](EVALUATION.md) fixes six contrasts under each update rule, one eighteen-test Holm family, prediction-led criteria, a prespecified D-versus-E retention-led alternative, and all twenty retention guards for every primary contrast. Report every arm, failed guard and acquisition result. The D/C comparison changes both route topology and route count; it does not isolate the causal benefit of a shared expert.

Before fresh reporting, lock approved documents plus the tested implementation and analysis source. Non-performance bug fixes during preflight are permitted and logged; scientific changes to composition, routing, margins, buffers, seeds, matrix or diagnostics require a prospective amendment and approval. After fresh reporting starts, preserve failed/invalid artifacts and stop on a validity failure; do not silently rerun a modified study. Charge all costs. A budget exhaustion produces an explicitly incomplete study, not a selected subset of favorable environments.

After an approved implementation, run the locked study once, verify and publish all positive/negative/mixed findings, then stop. No result automatically authorizes Stage 7B or reopens M2/M3/M4. Current stopping point: **publish this design and wait for final protocol approval**.
