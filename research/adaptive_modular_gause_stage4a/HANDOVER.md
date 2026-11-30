# Proposed passive handover — not implemented or executed

The working architecture remains matching, provisional A-GEM, independent fixed experts and causal task-label EMA serving. Responsibility transfer changes a protection record; it does not train a backup or change prediction routing. The offline results do not justify deploying this procedure on the current benchmark.

## Records and common establishment

For each designated capability, keep an explicit capability identifier, observed task label, version/evidence status, incumbent(s), evidence timestamps, last verified losses, threshold reference, assessment query count and last handover time. A capability can be `unobserved`, `uncovered`, `verified`, `uncertain`, or `version_unverifiable`. “Verified” here means passing an empirical operational check, not a confidence guarantee. Never equate an owner ID with proven competence.

The fixed and dynamic comparison arms must use **the same** procedure to establish responsibility the first time a capability passes verification. At a scheduled check, evaluate each expert on the same causal assessment buffer. Among adequate experts, select the unique current EMA server if it is adequate. If no such retrievable expert exists, leave the capability uncovered/uncertain; do not assign a nominal owner and claim coverage. Tie resolution cannot manufacture reliable retrieval. Before establishment, use the same historical-recipient fallback protection in both arms and record it separately from verified responsibility. If the incumbent later fails verification, flag the failure; fixed responsibility does not silently migrate.

## Candidate decision and coordinated transition

1. **Locate an actual obligation.** The current learning recipient i must protect inactive s and be about to learn another task. Require current incumbent adequacy as well as receiver adequacy to study release of redundant protection. Replacing an already incompetent owner is a separate repair mechanism, not counted as successful release.
2. **Find a pre-existing alternate j.** Its historical-quality assessment must satisfy the fixed absolute requirement and incumbent-relative tolerance. Query only examples observed before the decision. No independent evaluator, future trace or hidden task-version label may enter this decision.
3. **Check evidence suitability.** Require enough examples, version-consistent provenance, bounded age and a predeclared assessment schedule. Record repeated reuse. If evidence is stale, ambiguous or unsupported, defer. A small empirical margin does not establish statistical safety.
4. **Measure release value at the same state.** Compute the inherited A-GEM direction with and without s, using current feedback already available to the learning allocator and a fixed replay sampler. Require normalized first-order descent relief ≥.01. Do not form or commit a trial θ update. Inspect remaining-task conflicts because A-GEM's aggregate halfspace can rotate unfavorably.
5. **Check receiving cost.** Recompute the receiver's reference with s added and diagnose the restriction on its hypothetical current-task gradient. Defer if that added normalized cost exceeds .01. This is a local conservative guard, not an estimate of all future receiver demands.
6. **Check unchanged-server retrieval.** Before seeing new prediction targets, require EMA's unique preferred expert for s to be j. Recheck at commit time. A tie or another selected expert blocks transfer. Do not overwrite EMA, route by evaluator performance, or introduce a new router.
7. **Establish before releasing.** Prepare Z′ by first adding zⱼₛ=1, with valid protected replay evidence for s. Revalidate model/evidence/EMA revision numbers; abort if any changed. Only then set zᵢₛ=0 and commit the pair as one transaction, before the current parameter update. This avoids a deliberate zero-owner intermediate state in the ledger. It does not guarantee true competence.
8. **Monitor.** At later scheduled checks track adequacy, served capability, coverage loss, returning-task performance, donor relief and receiver cost. On a failure retain the receiver obligation; restore donor co-protection only if it is still adequate. If neither is adequate, record uncovered capability. Restoring a label cannot restore forgotten weights. No implicit checkpoint rollback, retraining, copying or extra protection update is allowed.

Limit to one transfer per decision and a 100-update per-capability cooldown in the conditional design. These are untuned stability parameters, not validated choices. Require two consecutive scheduled passes, but do not call them independent samples when the buffer is unchanged. Assignment stability and true retention still need a prospective test.

## Drift, memory refresh and capability versions

The saved benchmark labels both versions of A as task 0. Its FIFO overwrites old-A evidence within two changed-A batches; its single EMA column cannot request both meanings of A. The independent evaluator knows versions, but a manager must not borrow that knowledge.

A valid future registry must keep old obligations until an **explicit relevance decision** retires them. On suspected drift, mark affected verification uncertain; never relabel refreshed observations as proof of old capability. Pinning old evidence, creating a new version token and retaining new evidence all consume the same fixed memory allowance. If five capabilities require storage, the old four-way 16/16 partition no longer suffices; a new allocation contract is needed. This is an architectural design issue, not a silent implementation adjustment.

For the current task-label interface, an old/new-A handover is therefore blocked. Stable tasks B–D can be studied without interpreting A's latest buffer as an old-A certificate. Changing the server or providing version labels would change the problem and needs separate authorization. The proposed initial Stage 4B below is explicitly conditional on resolving this contract; no version manager was added in Stage 4A.

## Limits

This protocol deliberately preserves the last *empirically adequate* incumbent until a recipient passes the checks. It cannot promise never to release the only truly adequate copy: finite noisy assessment may be wrong, and subsequent updates may degrade both experts. Mathematical guarantees would need stronger distributional, curvature, drift and confidence assumptions. See [counterexamples C–F](MATHEMATICS.md).

Active migration is a different operation. If no adequate backup exists, this procedure returns “no candidate.” It does not train a weaker expert, distill, copy weights or spend additional update steps to create one.
