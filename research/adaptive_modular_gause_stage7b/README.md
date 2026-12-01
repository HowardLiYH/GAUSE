# Stage 7B: learned sparse routing — design for review

**1 December 2026: authorized diagnosis and protocol design completed; stopped for approval. No new neural training or learned-router implementation has occurred.** Stage 7A's 288 trajectories and failed overall-benefit decision remain preserved.

Start with the [diagnosis](DIAGNOSIS.md), [proposed protocol](PROTOCOL.md), [methodological assessment](DESIGN_REVIEW.md) and [recommendation](RECOMMENDATION.md). Supporting documents specify [complete gradients](MATHEMATICS.md), [causal protection and historical routes](PROTECTION.md), [evaluation](EVALUATION.md), [resources](RESOURCES.md), [primary literature](LITERATURE.md), [future verification](VERIFICATION_PLAN.md), [reproduction](REPRODUCE.md) and the [current roadmap](ROADMAP.md).

The diagnosis finds conditional-mean within-capability route complementarity. For C/A-GEM before recurrence, best fixed-path loss is .385214 and the target-informed per-input oracle is .094636. No causal router has achieved that oracle. Perfect fixed-path selection would repair only 7/20 failed served guards versus F, so retrieval alone does not explain the retention problem.

The candidate uses four width-7 experts plus a 52-parameter linear top-2 router: **444 trainable parameters**, at most 448, and the same **14,336-byte manager/evidence budget**. The proposed eight-architecture × SGD/A-GEM × twelve-environment × two-initialization matrix has **384 trajectories**, conditional on separate approval and full empirical resource/verification gates. No noisy gate, balancing loss, gate freeze or additional protection sweep is proposed.

## Progress checklist

- [x] Archive the previous README, preserve the user's directive and hash prior evidence.
- [x] Freeze the bounded read-only diagnosis plan, source and inputs before running it.
- [x] Complete the saved-state analysis without fitting or updating a learner.
- [x] Review the focused primary literature and its applicability limits.
- [x] Derive expert/gate gradients and explain hard-membership discontinuities.
- [x] Specify causal learning, per-example historical routes and current-function A-GEM protection.
- [x] Specify capacity controls, common memory layout, actual work accounting and CPU gate.
- [x] Specify fresh seeds, primary comparisons and all twenty retained endpoints.
- [x] Independently verify diagnosis summaries, static design metadata and preserved sources.
- [x] Prepare the protocol, figures, reproduction record and recommendation for publication.
- [x] Stop for separate implementation/experiment approval.
- [ ] Implement a learned router — not authorized yet.
- [ ] Run candidate numerical checks, all-sixteen preflight and empirical CPU gate — not started.
- [ ] Execute any of the proposed 384 reporting trajectories — not authorized yet.

[Exact authorization](USER_DIRECTIVE.md), [diagnosis source/input lock](configs/diagnosis_lock.json), [static design and saved-state checks](verification/design_checks.json), [CPU ledger](results/resource_ledger.jsonl), [proposed-design source lock](verification/proposal_lock.json), [publication integrity](verification/publication_checks.json), [source/data manifest](verification/artifact_manifest.json). The earlier Stage 7A “no Stage 7B” stopping statement was superseded only for the bounded diagnosis/design authorized here; it was not superseded by permission to train.
