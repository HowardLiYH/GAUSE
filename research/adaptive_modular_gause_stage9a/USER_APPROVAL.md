# Stage 9A — Independent CLEAR Validation: Conditional Execution Approval

I have reviewed the completed Stage 8 consolidation package at commit `38fb697eeb9521866dd0d9bd3a5b94258f2f4113`.

I agree with proceeding to independent validation using the proposed CLEAR-10 temporal recurrence study.

Our objective is now to determine whether the mechanisms and architectural trade-offs observed in synthetic regression remain meaningful on a substantially different real-world classification problem.

I approve the proposed study in principle, subject to the following bounded prospective amendments and mandatory verification gates.

## 1. Preserve the research scope

Retain the proposed CLEAR-10 release, official train/test separation, bucket-0 MoCo features, observed context interface, disjoint recurrence halves, fixed recurrence schedule and development/reporting separation.

Do not modify the benchmark to favor modular architectures.

Describe the experiment accurately as a CLEAR-based delayed-recurrence extension using frozen features.

Do not claim official CLEAR leaderboard performance, end-to-end representation learning or autonomous context discovery.

## 2. Verify data and source availability

Proceed with the read-only data intake.

Verify:

- Actual feature archive availability.
- Feature dimension and class count.
- Official train/test membership.
- Bucket counts and feature provenance.
- Encoder training history.
- Duplicate and source-group separation where metadata permits.
- Dataset licensing and permitted artifact redistribution.
- Absence of future or test-label-dependent learner preprocessing.

Publish the exact intake manifest before fitting.

If the expected frozen features are unavailable or incompatible, stop for review rather than silently substituting another feature extractor or benchmark.

## 3. Candidate architectures and external baselines

Retain A, B, C, E, F and H, each under SGD and A-GEM.

Retain ER, DER++, ER-ACE and the proposed PVBF-D adaptation.

Add one simple linear ER comparator using:

- The same 2,058-dimensional feature/context input.
- Eleven output logits with bias.
- 22,649 trainable parameters.
- The same reservoir and replay-access ceilings.
- The same prequential observation contract.
- The same ER loss.
- The same prospective learning-rate grid and development selection procedure as the other external baselines.

This comparator tests whether nonlinear modular heads are necessary when strong frozen representations are available.

Do not compensate for the linear classifier's lower parameter count by granting it additional data, storage or updates.

Do not add other new architectures.

The amended matrix contains 17 configurations × 12 order randomizations × 2 paired initializations = 408 reporting trajectories.

Update the primary family to include C versus linear ER under both core update rules. This produces 16 primary prediction comparisons, with 3,840 environment/order–endpoint guard rows.

Update the development matrix, verification fixtures and resource arithmetic prospectively before fitting.

## 4. External baseline fidelity

Clearly distinguish the published methods from their bounded-resource adaptations.

For PVBF-D, verify the exact published ablation, equations, optimizer behavior, boundary semantics and persistent state.

Do not describe it as full PVBF.

For DER++ and ER-ACE, pin the official implementation sources and document the adapter changes.

Explicitly verify ER-ACE's behavior when classes recur across temporal domains, including minibatches containing only a subset of the eleven classes.

An unresolved material implementation ambiguity is grounds to stop for review, not invent a convenient replacement or silently drop a comparator.

## 5. Evaluation and statistical contract

Retain the proposed class-balanced prequential prediction error as the primary outcome.

Before fitting, specify its exact aggregation over examples, classes, halves and buckets.

Use class-balanced error for the twenty primary retention endpoints, and report ordinary accuracy and cross-entropy separately.

Preserve:

- The proposed two-percentage-point practical prediction margin.
- The two-percentage-point retention tolerance.
- Paired order-level inference.
- Two initializations averaged within each order.
- One prospectively fixed sixteen-test Holm family.
- All twenty retention endpoints.
- Every order-level harm and guard failure.

Do not interpret twelve order randomizations of one fixed dataset as twelve independent datasets.

Do not introduce alternative success criteria after results.

## 6. Computational preflight

Retain the total 28,800 CPU-second ceiling, 3,600-second analysis reserve, memory constraints and CPU-first workflow.

Update the resource gate to:

charged CPU + 2 × 408 × slowest complete preflight CPU + 3,600 ≤ 28,800.

The full preflight must reproduce the computational complexity of ten observed context identities, not merely repeated examples from two development contexts.

Use development-only features and artificial context labels for resource stress testing if necessary.

Match reporting packet counts, context cardinality, matching-map enumeration, replay workload, evaluator sizes, diagnostic frequency and artifact serialization.

Such artificial-context runs are engineering checks, not validation outcomes.

Do not access official test outcomes or reporting-stream training examples for development or resource tuning.

If the full verification or resource gate fails, stop for review.

Do not silently remove baselines, reduce reporting repetitions, thin diagnostics or increase the budget.

## 7. Scientific contribution and paper framing

Use fine-grained C as the principal experimental modular candidate, not a validated superior algorithm.

Do not reintroduce learned-router G or mandatory shared architecture D in this study.

The Stage 7B distinction between sparse per-example activation and dense minibatch learning exposure remains synthetic evidence. This CLEAR study does not independently validate the learned-routing mechanism because G is not included.

Consider the provisional broader manuscript title:

"Modular Computation and Knowledge Retention: A Resource-Constrained Study of Continual Learning."

Preserve the distinctions between useful module contributions, acquired competence, update exposure, actual parameter changes and retained functions.

Do not claim novelty merely from combining established MoE and continual-learning mechanisms.

## 8. Authorization and stopping condition

I authorize the bounded protocol amendments above, data intake, faithful implementation, verification, development-only learning-rate selection and full computational preflight.

Conditional reporting execution is authorized only if all amended prospective contracts, data/source checks and measured resource gates pass.

Freeze the final protocol, implementation, data manifests, selected learning rates and statistical analysis before opening reporting outcomes.

Complete the independent validation study once.

Publish every positive, negative and mixed finding, including all failed guards, resource measurements, limitations and reproducibility artifacts.

Update the README, roadmap and checklist, then stop for review.

Do not reopen the original affinity mechanism, gradient-protection variants, learned-router experiments, shared-expert optimization or other historical branches.

Do not initiate a second independent benchmark automatically.

After Stage 9A, reassess our scientific contribution and manuscript readiness using the full body of evidence.