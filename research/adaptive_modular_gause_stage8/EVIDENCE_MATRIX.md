# Complete evidence matrix

Read each row within its own experimental contract. No cross-stage effect size or pooled p-value is computed. “Prospective” means a local protocol/source lock before that study’s reporting, not external preregistration. Diagnostic metrics do not inherit the status of primary tests. Counts of checkpoints, modules and probes are not independent sample sizes. [Machine-readable CSV](EVIDENCE_MATRIX.csv) · [JSON](EVIDENCE_MATRIX.json).

## H0 — Original GAUSE is a fixed reward-independent specialist algorithm.

Source: [preserved report](../initial_review/audit/02_math_and_implementation_audit.md). Evidence: **mathematical/audit**.

- **Mechanism:** Affinity reinforcement and generalist/commitment penalty.
- **Intervention:** Audit upstream implementations and headline equations.
- **Comparators:** Null assignment; explicit update equations.
- **Positive:** Recoverable implementations and historical experiments remain available.
- **Negative:** At least eight update loops; no single canonical algorithm. A zero-reward winner can still concentrate affinity.
- **Uncertainty:** Mathematical counterexamples refute universal statements; not population performance estimates.
- **Resources:** Read-only audit; source variants differ in lambda and memory.
- **Limitations:** Historical real-data studies are not controlled neural benchmark replication.
- **Unresolved:** Which historical real-data claims survive matched causal reruns is unestablished.

## H1 — High SI and retention establish useful competition.

Source: [preserved report](../reconciliation/REPORT.md). Evidence: **exploratory development/reconciliation**.

- **Mechanism:** Winner-frequency concentration; population memory.
- **Intervention:** Reconcile imported tabular pilot and reproduce targeted cases.
- **Comparators:** Random-winner null; six-slot monolith; first-fit; heterogeneous-skill oracle.
- **Positive:** Heterogeneous-skill setting offers nontrivial allocation: selected variant regret .09696 vs first-fit .14827, oracle .03239.
- **Negative:** Null SI about .661-.663 reproduces headline .650. Capacity-matched monolith .253 vs population .283 post-reactivation. Reference favorable in 1/14 development environments vs selected plain baseline.
- **Uncertainty:** 14560 imported runs, 20 paired seeds; only 24 targeted reruns. Seed dispersion is not independent-environment inference.
- **Resources:** 14 development environments x 52 arms x 20 seeds; tabular capacity matched where stated.
- **Limitations:** Post-update regret; baseline selection exploratory; exogenous heterogeneous skills confound population/average-skill monolith.
- **Unresolved:** Shared-parameter interference not tested here.

## H2 — Commitment improves isolation with shared linear learners.

Source: [preserved report](../linear_pilot/RESULTS.md). Evidence: **bounded pilot/exact equivalence**.

- **Mechanism:** Routing among linear parameter blocks.
- **Intervention:** Linear pilot with dormant/changed tasks and indexed monolith.
- **Comparators:** Fixed allocation; competence; round robin; indexed monolith.
- **Positive:** Fixed/V4 retain dormant B after changed A; indexed monolith reproduces corresponding partition.
- **Negative:** V4/fixed identical up to permutation; only serving tie differences. No uniquely competitive mechanism demonstrated.
- **Uncertainty:** 60 trajectories; exact state equivalence is implementation evidence, not broad generalization.
- **Resources:** 48 primary + 12 indexed controls; 16 trainable parameters.
- **Limitations:** Indexed monolith is a parameter bank, not a fully shared nonlinear model.
- **Unresolved:** Nonlinear task grouping needed separate test.

## H3 — Historical commitment can discover useful nonlinear grouping.

Source: [preserved report](../neural_pilot/REPORT.md). Evidence: **prospective pilot with limited inference**.

- **Mechanism:** Whole-network expert allocation at equal weights.
- **Intervention:** Neural go/no-go with homogeneous/heterogeneous groupings.
- **Comparators:** Matching/fixed groupings; monolith; competence.
- **Positive:** Some homogeneous mean prediction advantages.
- **Negative:** Joint criterion fails; heterogeneous means worsen; apparent homogeneous benefit dominated by one environment.
- **Uncertainty:** 144 reporting trajectories but only 3 independent environments; intervals cross zero on favorable contrasts.
- **Resources:** 448 total parameters.
- **Limitations:** AB/CD grouping omitted; narrow generator and initial phase.
- **Unresolved:** Grouping coverage and assignment penalty diagnosis.

## H4 — Commitment learns the right grouping and continued reassignment helps.

Source: [preserved report](../assignment_followup/REPORT.md). Evidence: **prospective follow-up; diagnostics descriptive**.

- **Mechanism:** Assignment stability vs competition.
- **Intervention:** Balanced grouping coverage and frozen/continuous allocation.
- **Comparators:** Ordinary matching.
- **Positive:** Matching finds grouping in 12/12 trajectory instances; frozen and continuous matching identical.
- **Negative:** V4 finds 8/12, misses AB/CD; continuous V4 mean harms are uncertain.
- **Uncertainty:** 6 fresh environments, 2 initializations; 120 reporting + 10 profile runs. Instances are not 12 independent environments.
- **Resources:** 448 weights; matched neural stream.
- **Limitations:** Freezing changes responsiveness; no universal freezing conclusion.
- **Unresolved:** Repair entry barrier without harming retention?

## H5 — Quality-gated commitment repairs overcommitment.

Source: [preserved report](../quality_gate/REPORT.md). Evidence: **prospective intervention + exact counterexample**.

- **Mechanism:** Bounded quality gain vs affinity advantage and penalty.
- **Intervention:** Fixed delta=.05 gate.
- **Comparators:** Ordinary matching and original commitment.
- **Positive:** First-B entry repaired 4/4 relevant cases; grouping 12/12 vs 8/12.
- **Negative:** More interference with old A; no reliable joint advantage over matching.
- **Uncertainty:** 96 reporting + 8 profile trajectories; 6 environments; math barrier lambda*(1+1/R)=1.875 exceeds bounded quality range at R=4, lambda=1.5.
- **Resources:** Same 448-weight benchmark.
- **Limitations:** Repairing grouping does not establish retention; gate is not reward independence.
- **Unresolved:** Can estimated interference improve allocation enough?

## H6 — Allocate using learning gain minus old-capability damage.

Source: [preserved report](../interference_allocation/REPORT.md). Evidence: **prospective experiment**.

- **Mechanism:** One-step candidate gradient effects with causal evidence.
- **Intervention:** Practical interference-aware learning allocation.
- **Comparators:** Matching; gain-only allocation.
- **Positive:** Gain-minus-damage improves over gain-only.
- **Negative:** Matching wins mean prediction in all 6 environments under both return conditions; overall criterion fails.
- **Uncertainty:** 96 reporting trajectories; 6 independent environments.
- **Resources:** Matched operational evidence; extra candidate computations counted in source report.
- **Limitations:** Small evidence and one-step objective; best comparator is simple matching.
- **Unresolved:** Is estimated damage the limiting factor?

## H7 — Accurate one-step assessment will close the matching gap.

Source: [preserved report](../privileged_rollout/REPORT.md). Evidence: **prospective privileged bound/negative result**.

- **Mechanism:** Fresh target-informed rollout assessment.
- **Intervention:** 24 privileged runs plus 96 reused baseline runs.
- **Comparators:** Matching; practical interference allocation.
- **Positive:** Privileged improves practical allocation by roughly 3-4%.
- **Negative:** Still worse than matching by 8.43% and 11.77% in the two conditions; all joint gates fail.
- **Uncertainty:** 6 environments; ordinary 95% intervals [1.58,15.28] and [2.10,21.43] percent. Reused baselines are not fresh replication.
- **Resources:** 742400 extra assessment labels/run; 771200 total vs 28800; 106496 temporary assessment bytes; cumulative charged ledger 555.791 CPU s includes prior work.
- **Limitations:** Privileged evaluator cannot be deployed; one-step oracle does not rule out all future allocators.
- **Unresolved:** Long-horizon mechanism unsupported; original development closed.

## H8 — Original GAUSE supports a superior algorithm publication.

Source: [preserved report](../final_reassessment/REPORT.md). Evidence: **historical synthesis/closure**.

- **Mechanism:** Audit of claims and cumulative evidence.
- **Intervention:** Final reassessment and closure.
- **Comparators:** Capacity-matched and assignment-matched alternatives.
- **Positive:** Reproducible mechanism history and counterexamples are useful research artifacts.
- **Negative:** Reward-independent allocation, SI-as-capability, unmatched retention and competitive-exclusion interpretations unsupported.
- **Uncertainty:** Synthesis only; no new inference from pooling stages.
- **Resources:** No new training.
- **Limitations:** M1-M6 stopped before every proposed mechanism was comprehensively investigated.
- **Unresolved:** A different architecture question requires separate authorization.

## S2 — Replay/projection makes modular allocation retain useful capabilities.

Source: [preserved report](../adaptive_modular_gause/REPORT.md). Evidence: **prospective experiment; diagnostics descriptive**.

- **Mechanism:** SGD, replay and aggregate A-GEM under historical recipients.
- **Intervention:** 12 arms, 6 fresh environments, 2 initializations, 2 conditions.
- **Comparators:** Matching and monolith alongside original/gated allocation.
- **Positive:** Replay improves some retention; A-GEM offers modest favorable trade-offs.
- **Negative:** No complete primary benefit criterion passes.
- **Uncertainty:** 288 trajectories; 54 primary contrasts; 1944 guards. Local prospective source locks, not external preregistration.
- **Resources:** 448 parameters; 128 replay examples; source report resource ledger.
- **Limitations:** Learning rate .1 and switching .03; later calibration changes both settings and scoring source.
- **Unresolved:** Can stable recipient allocation help?

## S3 — A ten-update hold reduces harmful switching.

Source: [preserved report](../adaptive_modular_gause_stage3/REPORT.md). Evidence: **prospective experiment**.

- **Mechanism:** Temporal persistence of update recipient.
- **Intervention:** 10 configurations x 12 environments x 2 initializations x 2 conditions.
- **Comparators:** Continuous counterparts; competence and balanced matching.
- **Positive:** Switching markedly reduced.
- **Negative:** None of 16 primary full criteria or four multiplicity-adjusted interaction tests passes.
- **Uncertainty:** 480 trajectories; 12 independent environments; interaction family separate.
- **Resources:** 380.891865 reporting worker CPU s; full ledger includes other work; 448 parameters.
- **Limitations:** Hold also delays responsiveness; switching count alone not causal mechanism.
- **Unresolved:** Population redundancy and feasibility of responsibility transfer.

## S4A — Population redundancy permits safe responsibility release.

Source: [preserved report](../adaptive_modular_gause_stage4a/REPORT.md). Evidence: **offline diagnostic**.

- **Mechanism:** Adequacy and projected-descent relief from dropping obligations.
- **Intervention:** Offline scan of 696 prior trajectories / 28536 deduplicated snapshots.
- **Comparators:** Existing matching/other allocation states; multiple diagnostic thresholds.
- **Positive:** Rare redundant adequacy states identified.
- **Negative:** No fully certified handover opportunity; noisy small buffers can falsely certify.
- **Uncertainty:** Reuses Stage 2/3 environments; snapshots not independent replication.
- **Resources:** Approximately 182.6 charged CPU s; no parameter updates.
- **Limitations:** Dropping a task rotates aggregate A-GEM half-space; relaxation need not be monotone. Old version memory can be overwritten.
- **Unresolved:** Need version-consistent reusable-capability test and reliable state estimates.

## S4A1 — A versioned reusable-capability setting can test retention honestly.

Source: [preserved report](../adaptive_modular_gause_stage4a1/REPORT.md). Evidence: **design only**.

- **Mechanism:** Separate A0/A1 capability records and hidden reusable components.
- **Intervention:** Design of calibration schedule and common evidence layout.
- **Comparators:** Same observations/capacity across proposed candidates.
- **Positive:** Explicit version identity and accounting remove old/new conflation.
- **Negative:** No empirical result established at this design stage.
- **Uncertainty:** No samples or training; hypotheses only.
- **Resources:** 115 observation slots; 14336 evidence/manager bytes.
- **Limitations:** Designed synthetic reuse may favor modular inductive biases.
- **Unresolved:** Independent real-data validation eventually necessary.

## S5A — Small causal buffers can certify functional expert state.

Source: [preserved report](../adaptive_modular_gause_stage5a/REPORT.md). Evidence: **bounded development/diagnostic**.

- **Mechanism:** EMA, discovery, freshness abstention and single-use audits.
- **Intervention:** 24 balanced-matching development trajectories.
- **Comparators:** EMA and conservative audit alternatives.
- **Positive:** Audit false-adequate rate about 1%, with explicit abstention.
- **Negative:** Audit detects only about 10% of adequate states; EMA false-adequate around 35-39%; readiness only 1/6 environments/rule.
- **Uncertainty:** 6 environments; 12000 eligible expert/version states per rule are correlated; probe uncertainty near threshold.
- **Resources:** 448 parameters, 14336 bytes; approximately 202.276 CPU s per subsequent ledger reconciliation.
- **Limitations:** lr .03/switch .1 and EMA source differ from Stages 2/3; not a controlled cross-stage improvement estimate.
- **Unresolved:** Comparative choice may be easier than absolute certification.

## S5A1 — Hybrid state improves comparative competence selection.

Source: [preserved report](../adaptive_modular_gause_stage5a1/REPORT.md). Evidence: **exploratory saved-state analysis**.

- **Mechanism:** Equal EMA/discovery blend on saved checkpoints.
- **Intervention:** Offline 2880 states, no new labels or updates.
- **Comparators:** Existing EMA; discovery; phase-aware estimators.
- **Positive:** Capability selection regret falls 92.8% SGD / 85.7% A-GEM, all 6 environments.
- **Negative:** Assignment regret +3.2% SGD / -36.9% A-GEM; joint both-rule gate fails.
- **Uncertainty:** Exploratory, motivated by Stage 5A outcomes even though analysis later locked.
- **Resources:** Final append-only ledger: new charge 149.576986 CPU s; combined 351.852721 including prior Stage 5A 202.275735. Earlier prose snapshots preceded the final delivery check; do not double count.
- **Limitations:** Better offline competence selection is not deployed continual-learning benefit.
- **Unresolved:** Retain EMA; investigate allocation constraints instead.

## S5C — Relaxing equal task counts improves resource allocation.

Source: [preserved report](../adaptive_modular_gause_stage5c/REPORT.md). Evidence: **prospective experiment**.

- **Mechanism:** Balanced/nonempty/unrestricted feasible mapping sets.
- **Intervention:** 432 trajectories across original and calibration settings.
- **Comparators:** Balanced matching; compare learning rules separately.
- **Positive:** Calibration nonempty prediction -14.63% SGD / -19.49% A-GEM, all 12 environments each.
- **Negative:** No reliable original-setting benefit; retention fails in 10/12 and 8/12 calibration environments; no complete primary success.
- **Uncertainty:** AGEM 95% [-21.71,-17.26]%, Holm 8.78e-9; two distinct settings not pooled.
- **Resources:** 522.545 charged CPU s; 432000 commits; 448 weights.
- **Limitations:** Concentration can increase dormant A1 interference; tie rule interpretation corrected without changing experiments.
- **Unresolved:** Can individual protection repair retention?

## S6A — Aggregate projection hides individual A1 gradient conflict.

Source: [preserved report](../adaptive_modular_gause_stage6a/REPORT.md). Evidence: **offline mechanistic diagnostic**.

- **Mechanism:** Sampled vs independent gradients; offline individual half-space projection.
- **Intervention:** 96 prior calibration trajectories; saved gradients only.
- **Comparators:** A-GEM vs offline capability GEM at the same states.
- **Positive:** Individual sampled constraints can be repaired while retaining current-gradient energy.
- **Negative:** Independent probe conflict remains; offline projection is not finite-step retention evidence.
- **Uncertainty:** 11424 saved updates; reused 12 environments, not new replication.
- **Resources:** 313.788111 charged CPU s; zero new neural trajectories.
- **Limitations:** State-conditioned calculation; sampled, distributional and finite-step claims differ.
- **Unresolved:** One prospective GEM repair test justified, not a sweep.

## S6B — Individual constraints repair nonempty A1 retention without prediction loss.

Source: [preserved report](../adaptive_modular_gause_stage6b/REPORT.md). Evidence: **prospective final protection experiment**.

- **Mechanism:** Capability-specific GEM vs aggregate A-GEM.
- **Intervention:** 144 fresh trajectories, 12 environments x 2 initializations x 6 arms.
- **Comparators:** Balanced/nonempty with SGD, A-GEM and GEM.
- **Positive:** Sampled A1 violations eliminated; some finite replay damage reduced; ordinary prediction cost within 5% margin.
- **Negative:** A1 served -0.62% / best -0.79%, uncertain; prediction +1.33%; no full repair, other guards fail.
- **Uncertainty:** 10-test Holm family; 20 endpoints; 960 guards; prediction +1.33% CI [.86,1.80], Holm .00038398.
- **Resources:** 550.322506 charged CPU s; equal 448 parameters / 14336 bytes / replay contract.
- **Limitations:** Independent conflicts persist despite sampled constraints; worse acquisition can reduce forgetting gap artificially.
- **Unresolved:** Standalone protection branch closed.

## S7A — Fine segmentation/shared computation improves CL at fixed resources.

Source: [preserved report](../adaptive_modular_gause_stage7a_execution/REPORT.md). Evidence: **prospective architecture study; diagnostic reuse descriptive**.

- **Mechanism:** Additive complete paths and dependency-aware learning/protection.
- **Intervention:** A-F x SGD/A-GEM x 12 fresh environments x 2 initializations.
- **Comparators:** F routing-matched whole experts; E nonempty; B balanced; A monolith.
- **Positive:** C/F A-GEM prediction -3.49%, Holm .00657. D/E best A1 -20.74%, Holm .0269. Useful shared contributions occur.
- **Negative:** No full criterion passes. D/C A-GEM prediction +5.58%, Holm .0289. C/F guards fail 10/12 environments.
- **Uncertainty:** 288 trajectories; 18-test Holm family; 2880 guards. C/F ordinary 95% [-5.05,-1.92]%.
- **Resources:** 1123.789778 charged CPU s; all 448 parameters / 14336 bytes. C full pipeline about 33% above F under A-GEM.
- **Limitations:** One synthetic benchmark; D/C changes sharing and route count; contribution not redundancy or semantic specialization.
- **Unresolved:** Does modest C/F effect transfer to a different real-data problem?

## S7Bdesign — Input-dependent composition leaves achievable routing opportunity.

Source: [preserved report](../adaptive_modular_gause_stage7b/DIAGNOSIS.md). Evidence: **offline opportunity diagnosis/design**.

- **Mechanism:** Saved-state fixed-path and target-informed per-input oracle.
- **Intervention:** Diagnose existing C states; design G/H controls.
- **Comparators:** Best fixed complete route; observed serving.
- **Positive:** Before-return conditional MSE .385214 fixed vs .094636 oracle under A-GEM.
- **Negative:** Perfect fixed selection repairs only 7/20 failed served guards vs F.
- **Uncertainty:** Reuses Stage 7A states; oracle uses targets; no deployable performance estimate.
- **Resources:** 193.953552 CPU s prior charge included in Stage 7B total.
- **Limitations:** No oracle-induced trained model; complementarity is necessary opportunity, not routing learnability.
- **Unresolved:** Does a causal learned router realize overall benefit?

## S7B — Learned top-2 input routing improves prediction and retention.

Source: [preserved report](../adaptive_modular_gause_stage7b_execution/REPORT.md). Evidence: **prospective learned-routing experiment; diagnostics descriptive**.

- **Mechanism:** Selected-softmax task gradients through experts and linear gate.
- **Intervention:** A-F,H,G x SGD/A-GEM x 12 fresh environments x 2 initializations.
- **Comparators:** H equal expert width; C modular reference; E/F strong whole-expert controls.
- **Positive:** G beats own best weighted fixed pair in 103/120 final A-GEM capability states (85.8%); useful contributions 78/96 module instances.
- **Negative:** All eight mean primary effects favor references; none survives Holm; all full benefit gates fail; guards fail in all 12 environments for every contrast.
- **Uncertainty:** 384 trajectories; eight-test family; 1920 guards. G/H A-GEM +3.99% CI [.45,7.53]%, Holm .21339. 120 probe states are not 120 independent environments.
- **Resources:** 1714.371319 charged CPU s including design; A-F448, H392, G444 weights; all 14336 bytes. G/H full-pipeline CPU 2.01x; prediction+learning 1.58x.
- **Limitations:** G/H changes full allocation/training package; cold start and replay exposure differ; weighted fixed-pair minimum not a lower bound on dynamic served loss.
- **Unresolved:** Exposure/overlap framework and independent validation, not another router sweep.
