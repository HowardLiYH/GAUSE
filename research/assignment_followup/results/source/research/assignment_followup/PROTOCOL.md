# Locked assignment discovery versus continued adaptation study

This protocol is specified before reporting runs. It extends commit `9d35cae052317b9a30045bc3e24a3b2b5632c516` in a separate directory, preserving its scientific source and results. No new generator, serving rule, hyperparameter selection, full mechanism sweep or downstream application is introduced.

## Objective and causal comparisons

Distinguish useful discovery of task grouping from the benefit or cost of continuing to adapt learning assignment. The fifth arm, matching followed by freezing, is scientifically appropriate: it completes a two-by-two comparison of discovery method (V4-derived or matching) and subsequent policy (continue or freeze). A development-selected fixed map is a fifth reference arm.

For a discovery method p, let S_p be its complete trained state after the first A/B/C/D cycle. Two branches start from identical copies of S_p and identical future exogenous data and random tapes. Their difference estimates the effect of the specified continuation versus freezing intervention conditional on that discovery history. Neural weights, causal serving estimates, quality feedback and (for GAUSE) affinity updates continue to evolve; only training assignment is frozen.

The between-method comparison of frozen GAUSE and frozen matching compares entire discovery-and-training strategies. Their starting weights and serving histories differ. It does **not** isolate assignment maps while holding learned models constant. The interaction contrast is (L_G_cont − L_G_frozen) − (L_M_cont − L_M_frozen); negative values mean continuing is relatively more helpful for GAUSE.

## Fixed environment, models and resources

Use the previous [neural specification](../neural_pilot/SPECIFICATION.md) unchanged: four labeled nonlinear tasks from normalized sine/absolute-value families; eight Gaussian inputs plus task one-hot; two width-16 tanh learners with 448 total float64 parameters; SGD at .1 with norm clipping at 10; batch 16; independent quality batch 16; 256-example frozen noisy probes and 32-example frozen noiseless diagnostic probes; nine 100-update blocks A/B/C/D/A/B/C/D/A. A is either unchanged or rotates its projection orthogonally at round 400. Other tasks remain unchanged. One learner updates per round. No monolith or heterogeneous arm is added.

All rules are inherited without retuning: V4 lambda 1.5, EG eta 13/30; serving EMA rate .2; loss scale 1.01; matching switching cost .03; selected fixed map (1,0,0,1). Each complete trajectory has 900 updates and 14,400 gradient examples. Every arm receives both pre-update learner losses and the same post-update winner quality allowance. Evaluation/diagnostic targets and true family identities never enter assignment or serving.

**Environments are selected without model performance:** scan integers 12001 through 12100 in ascending order. Read only the unchanged generator's family permutation. Canonicalize the unlabeled pairing by mapping A's family to 0 and the other to 1, producing 0011, 0101 or 0110. Accept the first two seeds per group; stop when all three groups are full. If the range fails to fill a stratum, stop and revise the protocol before fitting models. Publish the inspected-seed log. No selection uses losses, transfer, activations or successful GAUSE assignments. This changes the sampled evaluation distribution to balanced groupings; it does not change the generator within an environment.

Use initialization seeds 4201 and 4202, both return conditions, all six environments and five arms: **120 reporting trajectories**. Seeds are fresh relative to the prior stage. Two initializations are averaged within each environment; there are six independent environments, not 12 or 120 independent environmental replications.

## Frozen-map extraction and exact branching

The branch point is immediately after update 400, before any return-task observations. Copy model parameters, log affinities, EMAs, ownership and last-recipient state, counts, trace prefix and evaluation history. Randomness in this implementation is supplied by immutable seeded data and pre-generated serving/allocation uniform tapes, rather than mutable RNG objects inside the loop. Copy the tapes and retain the same next index 400. Preserve byte-identical starting checkpoints for the two branches.

**GAUSE:** for each task r, count actual training recipients in the final 50 updates of that task's first 100-update block. Freeze the identity with the largest count. In a tie, choose the most recent recipient among tied identities. No learner-index preference or true-family information is used. Keep unbalanced maps (including 3/1 or 4/0 ownership); report their frequency and do not repair them with oracle knowledge.

**Matching:** freeze its declared balanced ownership map at round 400. This is the map actually maintained by its assignment optimizer, rather than an inferred latent allocation preference. Record the map and its agreement with recent dominant recipients. This extraction differs because matching has an explicit persistent map and GAUSE does not; comparisons between discovery methods must retain that qualification. Both interventions prevent future reassignment under their declared map.

The continuous arm is an exact continuation of the prior algorithm. A frozen arm updates the same model selected by its frozen map, using the same SGD, independent quality batch and causal EMA rule. Frozen GAUSE also continues its EG affinity updates as a shadow state, preserving all operations except affinity's influence on training assignment. Prediction serving remains the common causal EMA server and is never forced to use the frozen training map.

## Measurements

The primary endpoint is **mean pre-update served MSE over rounds 400–899** (500 post-branch updates). Report its cumulative sum and the full 900-round counterparts. Exact shared prefixes make the within-parent post-branch contrast the direct intervention comparison.

Retain zero-shot unchanged-task return losses, all 0/1/5/20/50/100-update recovery curves, B/C/D probe loss immediately after the first returning-A block, final probe performance, task grouping, switching, gradient alignment and local positive/negative transfer. Both original-A and changed-A probes remain stored.

For any frozen event, define served task loss s_r = ell_(server(r),r), offline best available b_r = min_i ell_(i,r), and serving gap h_r = s_r − b_r. Report s, b and h at acquisition end, each return and the post-A dormant checkpoint. An increase in b indicates worse available measured capability; an increase in h indicates poorer retrieval by the causal server. The offline minimum uses held-out targets and is **not** a deployable baseline; finite-probe minima may be optimistic. The same decomposition on observed minibatch losses is a secondary hindsight diagnostic, also never an allocator input.

Per-update dormant damage holds the pre-update server fixed and measures each previously seen inactive task's diagnostic loss before and after SGD. Positive and negative changes are summed separately after the branch. They are local path diagnostics, not independent observations or a theorem about future outcomes. Family grouping after projection drift is a coarse label-based diagnostic, not an oracle compatibility rule.

## Predefined margins and uncertainty

For a candidate C and baseline B, average initialization outcomes within environment e, then define relative harm d_e = (L_C,e − L_B,e)/L_B,e. Negative is better. All six environments receive equal weight, equivalently equal weight to the three balanced group strata. Report all six paired values and each two-environment grouping mean. Main descriptive intervals are paired Student-t intervals on these six values (df=5), with 95% two-sided intervals. Also report stratified percentile intervals by enumerating 64 ordered resamples: two draws with replacement from the two environments in each of three fixed groups. These are exploratory, small-sample intervals with no multiplicity-adjusted confirmatory claims; neither initialization seeds nor rounds are treated as additional clusters.

Practical benefit margin: **10%** mean reduction. Practical equivalence/noninferiority margin: **5%**. Protection tolerance for each environment and metric: max(.01 absolute MSE, 10% of the baseline). The four protected endpoints are served and offline-best unchanged-task zero-shot return MSE and served and offline-best B/C/D MSE after the first A return.

1. **Continued GAUSE justified:** versus frozen GAUSE, at least 10% mean relative post-branch improvement in both return conditions, 95% interval entirely below zero, improvement in at least four of six environments and all three group means, with no protected endpoint exceeding its harm tolerance in any environment. Otherwise report which components fail; prediction benefit alone is insufficient.
2. **GAUSE discovery-strategy advantage:** apply the same benefit and protection rule to frozen GAUSE versus frozen matching. This supports an end-to-end discovery advantage, not a pure map effect.
3. **Simpler frozen policy supported:** frozen versus its continuous parent is noninferior if the upper one-sided 95% bound for mean relative harm is below +5% in both conditions and the same protection rule passes. Equivalence on post-branch prediction is assessed separately: the 90% two-sided interval must lie wholly inside [−5%,+5%] in both conditions (TOST-style screen under the t assumptions). Failure to detect a difference is not equivalence. Retention equivalence is not inferred from prediction equivalence.
4. **Matching as a sufficient simpler discovery control:** evaluate frozen matching versus frozen GAUSE with the same noninferiority/protection screen. A passing result supplies no need for a GAUSE-specific discovery claim in these environments; a wide inconclusive interval supplies no proof of comparability.
5. **Freezing protects dormant capability:** separately evaluate frozen versus continuous on post-A served and best-available dormant losses, especially in the changed condition. Call a clear protection signal only if mean relative reduction is at least 10%, the 95% interval is below zero and at least four environments improve. Always show the serving-gap decomposition.

The selected fixed reference, continuous GAUSE versus continuous matching, grouping diagnostics, interaction contrast and all recovery curves are reported regardless of the gate outcomes. Any new explanatory analysis is labeled post-hoc and cannot change these criteria. A result can remain inconclusive or favor replacing the current mechanism.

## Execution, verification and stopping

Before reporting, verify exact continuous continuation against the untouched neural implementation, byte-identical branch starts, frozen recipients with continuing weight/EMA/EG updates, label-permutation invariance, evaluation noninterference and exact resume. Reuse the prior scientific preflight; do not refit or tune generators/hyperparameters. Profile two complete five-arm cells on independent environment 13001, initialization 4301, both conditions. Reserve four times the slowest cell's measured CPU cost for the 24 reporting cells and enforce the total **7,200 CPU-second ceiling** with at most two workers and one numerical thread per worker.

Shared prefixes are executed once per parent/cell and charged once to actual experiment CPU. Each conceptual trajectory still receives 900 updates. Report actual job CPU, tail CPU, shared-prefix CPU and an amortized per-trajectory cost separately; do not sum duplicated prefix charges. A dispatch ledger reserves the profiled upper bound before each job pair. If interrupted before completion is recorded, its reservation remains charged on resume rather than silently discarding unknown CPU use. Prefixes and immutable starting checkpoints are retained, alongside complete per-run traces and final checkpoints. Historical source/results remain unchanged. Source and protocol hashes are locked before profiling/reporting; reporting results never select parameters.

Stop after this bounded study, analysis and delivery. No full M1–M6 sweep, affinity ablation, serving modification, downstream control experiment, GPU/cloud job or new GAUSE release is authorized by this protocol.
