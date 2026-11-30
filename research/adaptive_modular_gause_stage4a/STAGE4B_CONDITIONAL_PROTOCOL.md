# Conditional Stage 4B protocol — NOT STARTED / NOT AUTHORIZED

**Decision from Stage 4A: do not launch this comparison on the current benchmark.** Zero sampled opportunities satisfy the joint competence, release-value and retrieval requirements in either matching reference across all three thresholds and both replay-capacity diagnostics. The following is a concrete reviewable design, not an executable launch authorization or a prospectively registered completed experiment.

## 1. Question and prerequisite gate

If existing adequate substitutes occur often enough, does moving their retention obligations improve online prediction while preserving old capabilities relative to keeping verified obligations fixed?

Before implementation/reporting, require a separately approved design to resolve capability versions, the bounded assessment contract and an application-motivated opportunity setting. A reusable-capability setting must be justified by the intended task distribution, not selected because the dynamic arm wins. Preserve the current benchmark as a negative-control result. Do not create backups or use privileged evaluator labels to make the intervention activate.

An initial prospective **development gate**, only after explicit authorization, would require at least five causal eligible decisions in at least four of six separate development environments, with independent diagnostics showing ≥90% adequacy among those candidates and no inconsistent version evidence. These are proposed activation/feasibility gates, not statistically certified safety thresholds. Failure ends the study before reporting; no parameter sweep is permitted. Stage 4A already fails the opportunity requirement, so even this development run is not presently recommended.

## 2. Comparison arms

All arms use identical adaptive balanced matching, two width-16 experts, common initializations and streams, one committed current update per step, and the existing causal EMA prediction server. There is no routing change, copy, reset or distillation.

| Arm | Protection contract | Purpose |
|---|---|---|
| H: Historical-recipient A-GEM | All previously acquired inactive labels protected in their historical recipient | Strong working baseline; not uniform protection |
| U: Uniform historical A-GEM | Every expert protects every acquired inactive label | Tests the cost of indiscriminate protection; membership does not certify competence |
| F: Fixed verified responsibility | Common verification/establishment procedure; no movement of established obligations | Controls the information and initial-placement benefit |
| D: Dynamic verified responsibility | Same establishment as F, then only the specified handover transitions | Isolates the value of moving existing obligations |
| S: Matching + SGD | No projection; same available data/observer assessment | Reference for protection costs and benefits |

H, U and S receive the same quality feedback, assessment buffers, threshold statistics, query schedule and diagnostic work as F and D, with responsibility decisions logged but inactive where appropriate. This avoids giving D extra information for free. H/U stay faithful to their protection definitions; the principal D–F contrast controls both information and initial establishment. An extra full-32-replay H result may be retained as a resource-context reference, but it is not the equal-split primary comparator.

## 3. Fixed candidate settings

These values are proposed now for future review, not tuned on a future reporting set. Their failure to activate the current corpus is documented.

- Primary absolute threshold: εₛ=.5 times the mean squared target from the first 64 causally observed quality examples for that capability. Freeze sum/count once available. The .25 and .75 thresholds remain diagnostic sensitivities; they do not select a winning policy after reporting.
- Require both incumbent and receiver to pass absolute adequacy; receiver deterioration must be ≤max(.01,.10×incumbent assessed loss). Require an empirical receiver margin of .05 times the causal zero baseline. Margin failures defer rather than relax the threshold.
- Primary storage proposal for **four stable capabilities**: 14 replay plus 16 separate assessment examples per capability, 120 total examples. Reserving eight historical example slots pays for a 768-byte verification ledger within the original 128-slot byte allowance. The offline 16/16 gradient sensitivity is therefore a diagnostic, not an exact rehearsal of this proposed 14/16 training budget. Assessment never supplies replay gradients; replay never supplies verification loss. Any additional capability/version needing data requires a revised partition **before** launch.
- Verification schedule: every ten updates and immediately after an observed task transition, using only previously observed quality examples. Require 16 distinct assessment examples and at least 64 quality targets for the threshold reference; assessment age ≤300 updates. Two consecutive scheduled passes are required, without treating repeated examples as independent evidence.
- First establishment is identical in F and D: select the uniquely retrieved adequate expert at the first eligible scheduled check; otherwise remain unverified with the common historical fallback. Preserve a record of uncovered capabilities. A return visit is not permission to reset fixed responsibility.
- Transfer eligibility: current learner is incumbent of an inactive capability, both pass the joint criterion, normalized descent relief ≥.01, receiving-expert added cost ≤.01, no newly negative individually assessed remaining-task direction, unchanged EMA uniquely retrieves the receiver, valid version-consistent protected examples exist, and the 100-update cooldown has expired. At most one transfer per check; choose maximal release relief, then persistent expert/capability ID for ties.
- Prepare recipient protection, revalidate evidence/model revisions, then release donor in an atomic state transition. Follow [handover failure behavior](HANDOVER.md). A failure is an endpoint, not permission for unplanned recovery training.

All decision inputs must be logged with observation times; independent probes remain evaluation-only. No policy receives future returns, latent generator groupings, independent task probes or evaluator version identities.

## 4. Changed-task contract

The original changed-A condition must not be presented as a valid old-version handover test under a four-label FIFO/EMA interface. For an initial narrowly scoped approved study, unchanged returns can provide the primary stationary-capability contrast; changed-A can remain a separately reported stress test with A handover disabled, old-A loss explicitly tracked and version verification marked unavailable. It must not be pooled into a claimed full drift-capable algorithm.

If the scientific claim instead requires simultaneous verified preservation/retrieval of both A versions, Stage 4B cannot start until an observable version interface and an equal-budget memory partition are specified. A new router is not part of this proposal. The scope choice must precede fresh reporting data and requires user approval; no benchmark changes were made here.

## 5. Fresh environments and resource ceiling

Use six development environments, then twelve **fresh reporting environments**, two paired initializations and the unchanged/changed streams kept separate. Candidate seed ranges: 46001–46006 for development; 47001–47012 for reporting; initialization seeds 8401 and 8402. Before launch, audit every existing seed registry and raw run identity for collisions, then lock actual seeds by metadata only. The proposed numbers have not been used to generate or inspect streams in Stage 4A and are not asserted collision-free without that audit.

Five arms × twelve environments × two initializations × two conditions = **240 reporting trajectories**; at most 120 development trajectories across six environments if both conditions are retained. No additional test trajectory, rerun or failed attempt is free. A single CPU-first study must stay below 7,200 CPU-seconds with at most two workers and one numerical thread each. Proposed reservations: 900 tests/profiling, 1,500 development/gating, 3,600 reporting, 900 analysis/audit, 300 failure reserve. Profile before dispatch and reduce nonessential observer work or stop if conservative projected cost exceeds the limit; do not relax scientific controls.

Reserve and charge the same metadata block in every arm. [Resource accounting](RESOURCES.md) specifies a 768-byte ledger, including space to record an unverifiable fifth capability, **inside** the original stored-example byte allowance by reducing total examples to 120. Count every example-forward, gradient example, replay sample, assessment query, projection and committed update. Same-state benefit checks are extra computation even though they create no training trajectory. The final implementation must audit optimizer/transient workspace and elapsed CPU, not just parameter count.

## 6. Endpoints, analysis and practical success

Primary online endpoint: the inherited mean **pre-update served prediction MSE**. Primary retention guard family: the same six environment-level guards in the [Stage 3 protocol](../adaptive_modular_gause_stage3/PROTOCOL.md), including independent best capability and causal served performance on dormant/returning tasks. Preserve their formulas and acquisition references; do not substitute a new aggregate that hides a failed old task. Track old-A separately in the changed condition.

Main contrast D−F; D−H is the required strong-baseline comparison. U and S explain protection cost; beating U alone is insufficient. Average paired initializations within each environment first. For each contrast form (candidate MSE−reference MSE)/reference MSE in each environment; use the mean, two-sided Student-t 95% interval (df=11), and two-sided p value. Holm-adjust across the four primary tests if both conditions are confirmatory, or across two if only unchanged is confirmatory; lock that scope before reporting. Intervals are unadjusted screening summaries. Keep conditions separate. No test over checkpoint rows, transfers or seeds treated as independent environments.

Practical success requires ≥10% mean paired prediction improvement for D against both F and H, interval upper bound <0, Holm p<.05, improvement in at least eight of twelve environments and every prespecified stratum mean, and **all inherited retention guards passing**. For each of six endpoints in each environment, allowed degradation is max(.01,.10×reference endpoint), averaging initializations first. If the final implementation uses only an unchanged primary condition, lock that fact before reporting and do not promote the drift stress test to a second confirmatory success claim. Do not claim universality from twelve synthetic environments.

Secondary diagnostics: eligible/attempted/committed/aborted handovers; false verification; uncovered capability time; transfer duration and reversals; held-out population and served competence; current normalized descent relief; remaining-task gradient violations; receiver restriction; query staleness/reuse; compute and memory per achieved performance. Lower projection cost is not a success endpoint by itself. Report per-environment distributions, including zero-activation environments.

## 7. Stop rules and status

Stop before reporting if opportunity, verifier, version or budget gates fail. During execution, stop on data leakage, parameter-count drift, unequal memory/feedback, broken transaction ordering, duplicate seeds, corruption or budget exhaustion; preserve partial/failed attempts. Do not stop selectively because an interim performance comparison is unfavorable, and do not retune after reporting starts.

- [x] Conditional scientific design prepared in Stage 4A.
- [ ] User approval and scope/version decision.
- [ ] Implementation and seed/source lock.
- [ ] Development opportunity/resource gate.
- [ ] Fresh reporting trajectories.
- [ ] Prospective transfer evidence.

**All experiment boxes remain unchecked.** Current recommendation: retain this design as a conditional record and do not initiate Stage 4B on the existing benchmark.
