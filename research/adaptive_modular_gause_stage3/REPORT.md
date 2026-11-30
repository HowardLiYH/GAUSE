# Stage 3 report — stable learning allocation

**Completed research study, 30 November 2026.** Ten-update persistence markedly reduced recipient switching, but did not establish a reliable overall improvement. None of the 16 primary contrasts met the full prediction/retention criterion, and none of the four persistence-by-A-GEM interactions survived its separate multiplicity correction. Persistent gated GAUSE did not establish an advantage over persistent competence-only or matching. **Retain adaptive balanced matching as the working foundation; stop before Stage 4.** This decision does not assert universal matching superiority, equivalence of the policies, or failure of all possible stability mechanisms.

The package contains 480 reporting trajectories, 12 independent environments, two initializations, both return conditions, and ten configurations; 121 tests passed. All 5,614 prior tracked artifacts are preserved, with the previous root README archived exactly. The original GAUSE investigation remains closed. This is a separately authorized mechanism study, not a GAUSE v5 release or a validated superior algorithm.

Read the [directive](USER_STAGE3_DIRECTIVE.md), [design review](DESIGN_REVIEW.md), [mathematics](MATHEMATICS.md), [locked protocol](PROTOCOL.md), [progress checklist](README.md), and [reproduction guide](REPRODUCE.md). The [Stage 2 report](../adaptive_modular_gause/REPORT.md) and [historical final reassessment](../final_reassessment/REPORT.md) retain their original scope.

## Question and intervention

If a learner is repeatedly interrupted, allowing it a short uninterrupted period might improve skill development. We tested that idea by changing **when allocation decisions take effect**, while preserving the allocation scores and Stage 2 learning kernel. Persistent policies select immediately when the observed task changes, then every ten updates in that visit. Between selections, the same learner identity receives the updates. No future visit boundary or drift flag enters this decision.

The five policies are continuous/persistent quality-gated GAUSE, continuous/persistent competence-only, and the exact adaptive balanced matching baseline. SGD and A-GEM are crossed with all five. In figures, G-cont/G-hold denote the two gated policies; C-cont/C-hold denote competence-only. Matching retains its balanced map and switching penalty. Affinity updates use the actual committed learner, and the causal EMA server still predicts before the current target. The quality gate is a **selection-time property**; it need not hold during a commitment.

The two width-16 learners have 448 total parameters. Every conceptual trajectory commits 900 updates with 16 current examples per update and at most 128 stored historical examples. The task sequence is ABCDABCDA, 100 updates per visit. A shared, forced first A acquisition provides identical initial learning state before the ten arms branch. Thus the experiment estimates continuation effects conditional on that acquisition. Assignment persistence changes both continuity and response latency; it does not randomize an isolated number of switches.

## Design, locking and inference

Three previously inspected development environments provided one profile cell and six preflight cells (10 and 60 trajectories). Fresh reporting seeds were selected from 36001–36200 by accepting the first four in each pairing stratum, using metadata only. Selected seeds: 36001, 36002, 36003, 36004, 36005, 36006, 36008, 36009, 36011, 36012, 36013, 36017. Initializations: 8401 and 8402. The [seed audit](configs/seed_audit.json) records prior seed values and provenance. No reporting outcome selected an environment or interval.

Scientific source hash: `b4cb98edfbafa13052670b7760a685fc10f9093c26daaddca3e70db5e78c5ac5`. The [source lock](configs/source_lock.json), [protocol lock](configs/protocol_lock.json), and [reporting start record](results/reporting/start_lock.json) establish the sequence. This was a repository protocol lock, not external preregistration. The update kernel is the exact Stage 2 code object bound to an isolated allocation function; Stage 2 files/globals remain unchanged. Full-trajectory parity and held-interval checkpoint tests passed.

Primary loss is causal served MSE over rounds 100–899. Average two initializations within each environment; n=12, not 480. Report paired relative effects, two-sided t intervals with 11 degrees of freedom, and Holm p values across 16 primary tests. Interactions have a separate four-test family. Confidence intervals below are unadjusted. Inference remains conditional on this synthetic generator, balanced pairing design, two initialization seeds, observed task labels and one drift pattern.

Strong prediction benefit required all of: mean paired effect at most −10%; an interval entirely below zero; Holm p<.05; at least 8/12 improving environments; improvement in all three stratum means; and no environment-level violation of any of six protected endpoint tolerances. The tolerance is max(.01, 10% of the reference endpoint). No retention-led exception, interval sweep or post-hoc primary contrast was added.

## Absolute prediction and primary comparisons

Lower MSE is better. Acquisition is identical across the two return conditions, whose streams diverge later.

| Policy | Update | Unchanged primary MSE | Changed primary MSE | B/C/D acquisition MSE |
|---|---|---|---|---|
| Gated continuous | SGD | 0.20443 | 0.37703 | 0.35419 |
| Gated continuous | AGEM | 0.19940 | 0.36577 | 0.34827 |
| Gated persistent | SGD | 0.20693 | 0.38477 | 0.35396 |
| Gated persistent | AGEM | 0.20731 | 0.35673 | 0.34975 |
| Competence continuous | SGD | 0.24302 | 0.41271 | 0.39779 |
| Competence continuous | AGEM | 0.23241 | 0.38255 | 0.38774 |
| Competence persistent | SGD | 0.22625 | 0.40320 | 0.37051 |
| Competence persistent | AGEM | 0.23270 | 0.37385 | 0.38104 |
| Matching | SGD | 0.19378 | 0.35192 | 0.33044 |
| Matching | AGEM | 0.19071 | 0.34989 | 0.32744 |


Primary contrasts: **A**, gated persistent versus gated continuous; **B**, competence persistent versus competence continuous; **C**, gated persistent versus competence persistent; **D**, gated persistent versus matching. Update rule and return condition are held fixed. Negative relative effects favor the first policy. These are averages of paired environment ratios, not ratios of the aggregate table above.

| Condition | Update | Contrast | Paired effect | 95% CI (unadjusted) | Holm p | Improve / 12 | Failed guards / 72 |
|---|---|---|---|---|---|---|---|
| unchanged | sgd | A | +1.07% | [-4.57%, +6.71%] | 1.000 | 6 | 18 |
| unchanged | sgd | B | -6.64% | [-13.11%, -0.18%] | 0.630 | 11 | 9 |
| unchanged | sgd | C | -5.71% | [-14.15%, +2.72%] | 1.000 | 6 | 2 |
| unchanged | sgd | D | +6.39% | [+1.48%, +11.31%] | 0.248 | 0 | 21 |
| unchanged | agem | A | +3.34% | [-3.82%, +10.50%] | 1.000 | 5 | 14 |
| unchanged | agem | B | +0.28% | [-11.17%, +11.72%] | 1.000 | 7 | 9 |
| unchanged | agem | C | -8.49% | [-17.41%, +0.43%] | 0.783 | 6 | 1 |
| unchanged | agem | D | +8.23% | [-0.48%, +16.94%] | 0.783 | 1 | 21 |
| changed | sgd | A | +2.23% | [-5.11%, +9.58%] | 1.000 | 4 | 8 |
| changed | sgd | B | -1.14% | [-10.78%, +8.50%] | 1.000 | 7 | 6 |
| changed | sgd | C | -3.45% | [-11.67%, +4.78%] | 1.000 | 7 | 12 |
| changed | sgd | D | +9.52% | [+0.56%, +18.49%] | 0.589 | 2 | 33 |
| changed | agem | A | -2.45% | [-7.63%, +2.74%] | 1.000 | 7 | 6 |
| changed | agem | B | -1.65% | [-8.11%, +4.81%] | 1.000 | 6 | 2 |
| changed | agem | C | -4.08% | [-11.61%, +3.46%] | 1.000 | 7 | 12 |
| changed | agem | D | +1.94% | [-4.49%, +8.37%] | 1.000 | 4 | 30 |


No row passes the complete criterion. All rows violate at least one retention guard. For example, competence-only persistence with SGD improves unchanged-condition primary loss in 11/12 environments, with a mean −6.64% and an unadjusted interval below zero. It still falls short of the practical margin, does not survive Holm correction, and fails retention guards. This is descriptive evidence worth recording, not a validated stability gain.

Persistent gated GAUSE is descriptively worse than matching by +6.39%/+8.23% in the unchanged condition (SGD/A-GEM), and +9.52%/+1.94% after drift. Its mean advantage over persistent competence-only is −5.71%/−8.49% unchanged and −3.45%/−4.08% changed. None establishes the required affinity contribution. Matching has the lowest aggregate primary MSE within each condition/update comparison, but the study does not supply a universal ranking.

All 192 paired effects and all 1,152 retention guards are available, including unfavorable environments: [paired effects](results/analysis/paired_effects.csv), [guards](results/analysis/retention_guards.csv), [environment summaries](results/analysis/environment_summaries.csv), [full comparison table](results/analysis/comparisons.csv).

![Primary contrasts and unadjusted intervals](figures/02_primary_contrasts.png)

## Does stability interact with protection?

The interaction subtracts the SGD persistence effect from the A-GEM persistence effect in absolute MSE. Negative means a more favorable persistence effect under A-GEM; it does not mean superiority over matching.

| Condition | Allocation family | Absolute interaction | 95% CI (unadjusted) | Holm p |
|---|---|---|---|---|
| unchanged | gated | 0.00541 | [-0.00697, 0.01778] | 0.714 |
| unchanged | competence | 0.01706 | [-0.00627, 0.04039] | 0.524 |
| changed | gated | -0.01677 | [-0.03939, 0.00585] | 0.524 |
| changed | competence | 0.00081 | [-0.03516, 0.03677] | 0.961 |


Gated allocation after drift has a descriptively favorable interaction (−.01677), but its interval spans zero and Holm p=.524. There is no confirmed persistence-by-protection interaction. SGD and A-GEM therefore remain separately reported; Stage 3 does not retrospectively validate a universal choice of protection rule.

## Stability changed substantially; prediction did not improve reliably

The following are averages over environments after averaging initializations. Duration is the per-run mean length of uninterrupted same-task recipient runs, then averaged; it is not obtained by inverting an averaged switch count. Gate and disagreement percentages use the 800 continuation rounds. For competence/matching the gate column is a hypothetical diagnostic, not a property promised by those policies.

| Condition | Policy | Update | Within-visit switches | Mean duration | Gate violations (%) | Same-state disagreement (%) |
|---|---|---|---|---|---|---|
| unchanged | Gated continuous | sgd | 9.21 | 61.67 | 0.000 | 0.000 |
| unchanged | Gated continuous | agem | 9.83 | 61.70 | 0.000 | 0.000 |
| unchanged | Gated persistent | sgd | 0.71 | 93.86 | 0.521 | 0.844 |
| unchanged | Gated persistent | agem | 0.58 | 94.51 | 0.573 | 0.901 |
| unchanged | Competence continuous | sgd | 23.21 | 43.97 | 0.000 | 0.000 |
| unchanged | Competence continuous | agem | 19.50 | 45.78 | 0.000 | 0.000 |
| unchanged | Competence persistent | sgd | 0.58 | 94.42 | 0.484 | 1.083 |
| unchanged | Competence persistent | agem | 0.71 | 93.86 | 0.594 | 1.391 |
| unchanged | Matching | sgd | 0.17 | 98.15 | 0.167 | 0.000 |
| unchanged | Matching | agem | 0.17 | 98.15 | 0.161 | 0.000 |
| changed | Gated continuous | sgd | 32.83 | 31.48 | 0.000 | 0.000 |
| changed | Gated continuous | agem | 33.46 | 31.87 | 0.000 | 0.000 |
| changed | Gated persistent | sgd | 1.62 | 87.49 | 1.469 | 2.365 |
| changed | Gated persistent | agem | 1.58 | 86.41 | 1.505 | 2.490 |
| changed | Competence continuous | sgd | 48.33 | 22.51 | 0.000 | 0.000 |
| changed | Competence continuous | agem | 44.92 | 21.71 | 0.000 | 0.000 |
| changed | Competence persistent | sgd | 2.33 | 81.69 | 1.865 | 3.568 |
| changed | Competence persistent | agem | 2.21 | 82.99 | 1.630 | 3.505 |
| changed | Matching | sgd | 0.17 | 98.15 | 0.786 | 0.000 |
| changed | Matching | agem | 0.17 | 98.15 | 0.729 | 0.000 |


For gated SGD, within-visit switching fell from 9.21 to .71 unchanged and from 32.83 to 1.63 after drift. Matching was already stable at .17 switches per run in either condition. Thus making gated allocation more stable did not remove matching's descriptive prediction advantage. Fewer switches alone are not a sufficient explanation or success criterion.

Persistent gated assignments violate the hypothetical current quality gate on about .52–.57% of unchanged rounds and 1.47–1.51% of changed rounds. On held rounds specifically, the same-state continuous choice disagrees about .94–1.00% and 2.63–2.77%, respectively. These infrequent disagreements can still affect later states; they are not alternative full continuous-policy trajectories. The raw traces include committed/max quality, shortfall, gate excess, score and quality changes since selection. Aggregate maxima are means of trajectory maxima, not a global bound.

The experiment records 43,200 ten-update probe windows, including the shared acquisition. `commitment_windows.csv` contains before/after served and best loss, first-recipient improvement, actual duration, switch flags and online MSE. `assignment_durations.csv` records realized durations, including intervals longer than ten when reassessment retains the same identity. `switch_start_associations.csv` summarizes whether a recipient change at the window start accompanies subsequent probe improvement, preserving environment, initialization and phase. These are descriptive groups: some start switches are revisit changes, and the decision to switch responds to learner state. They do not identify the causal effect of a switch or prove that a switch was unnecessary.

![Stability and commitment costs](figures/05_stability_and_commitment_cost.png)

## Retention, serving and changed-task recovery

Each entry below is served MSE / best whole-task expert MSE. The latter is a capability diagnostic, not a target-informed serving policy. A-after-B occurs before the two conditions diverge. All six endpoints enter the per-environment guards, so favorable averages cannot cancel a failed environment.

| Condition | Policy | Update | A after B served / best | Unchanged return served / best | Dormant after A served / best |
|---|---|---|---|---|---|
| unchanged | Gated continuous | sgd | 0.69995 / 0.64647 | 0.42426 / 0.39473 | 0.31394 / 0.29445 |
| unchanged | Gated continuous | agem | 0.65078 / 0.62093 | 0.35793 / 0.34414 | 0.26508 / 0.26508 |
| unchanged | Gated persistent | sgd | 0.65255 / 0.61933 | 0.45816 / 0.41461 | 0.36199 / 0.32540 |
| unchanged | Gated persistent | agem | 0.62411 / 0.59638 | 0.39500 / 0.36496 | 0.31485 / 0.28928 |
| unchanged | Competence continuous | sgd | 0.88513 / 0.79283 | 0.58595 / 0.49226 | 0.50237 / 0.43818 |
| unchanged | Competence continuous | agem | 0.77321 / 0.72682 | 0.48267 / 0.44537 | 0.42255 / 0.40500 |
| unchanged | Competence persistent | sgd | 0.77133 / 0.70648 | 0.49366 / 0.44594 | 0.42700 / 0.37603 |
| unchanged | Competence persistent | agem | 0.71341 / 0.66732 | 0.43770 / 0.40447 | 0.34200 / 0.33269 |
| unchanged | Matching | sgd | 0.59055 / 0.57190 | 0.39318 / 0.38919 | 0.27798 / 0.27798 |
| unchanged | Matching | agem | 0.55840 / 0.54636 | 0.33947 / 0.33573 | 0.25262 / 0.25262 |
| changed | Gated continuous | sgd | 0.69995 / 0.64647 | 0.84991 / 0.81740 | 1.02300 / 0.97996 |
| changed | Gated continuous | agem | 0.65078 / 0.62093 | 0.69712 / 0.69368 | 0.85072 / 0.83761 |
| changed | Gated persistent | sgd | 0.65255 / 0.61933 | 0.82565 / 0.76398 | 0.85656 / 0.82211 |
| changed | Gated persistent | agem | 0.62411 / 0.59638 | 0.62172 / 0.58805 | 0.70247 / 0.66465 |
| changed | Competence continuous | sgd | 0.88513 / 0.79283 | 0.99436 / 0.88363 | 1.05747 / 1.00514 |
| changed | Competence continuous | agem | 0.77321 / 0.72682 | 0.76194 / 0.70476 | 0.85732 / 0.82335 |
| changed | Competence persistent | sgd | 0.77133 / 0.70648 | 0.84962 / 0.75557 | 0.86189 / 0.82646 |
| changed | Competence persistent | agem | 0.71341 / 0.66732 | 0.60259 / 0.58578 | 0.66793 / 0.66462 |
| changed | Matching | sgd | 0.59055 / 0.57190 | 0.75375 / 0.73749 | 0.67470 / 0.65774 |
| changed | Matching | agem | 0.55840 / 0.54636 | 0.64852 / 0.64507 | 0.57848 / 0.57640 |


For adaptation, aggregate changed-A online error and unchanged-return error answer different questions:

| Policy | Update | Changed-A online MSE | Other unchanged returns MSE |
|---|---|---|---|
| Gated continuous | sgd | 0.70430 | 0.18170 |
| Gated continuous | agem | 0.69420 | 0.16431 |
| Gated persistent | sgd | 0.68200 | 0.21743 |
| Gated persistent | agem | 0.65382 | 0.16566 |
| Competence continuous | sgd | 0.69232 | 0.24124 |
| Competence continuous | agem | 0.66562 | 0.18865 |
| Competence persistent | sgd | 0.67124 | 0.25721 |
| Competence persistent | agem | 0.64296 | 0.18725 |
| Matching | sgd | 0.60405 | 0.20531 |
| Matching | agem | 0.60709 | 0.20088 |


Persistence improves mean changed-A online error within both allocation families in this sample. It therefore does **not** support a simple claim that ten-step holds generally delayed changed-A recovery. Yet gated SGD loses overall because other unchanged returns deteriorate (.18170 to .21743), and matching still has lower mean changed-A error. Recovery curves at 0,1,5,20,50,100 updates are saved for every visit, with original-A and current-target capability distinguished. These checkpoint averages are diagnostics, not extra independent experiments.

The phase table also retains gradient conflict, projection frequency, energy and current progress. A-GEM's retained-energy summary is near one but does not imply no functional cost. SGD conflict is sampled by observers, while A-GEM can measure eligible native pairs more often; their conflict denominators differ. The raw validity masks and counts must be used rather than treating the two rates as equal-sample estimates. [Recovery data](results/analysis/recovery.csv) · [phase diagnostics](results/analysis/diagnostics_by_phase.csv) · [all aggregate metrics](results/analysis/aggregate_metrics.csv).

## Secondary Stage 2 analysis — existing data only

This section reads all 288 saved Stage 2 trajectories. It is separate from the fresh Stage 3 environments. No replay weight, serving rule, retention owner or model was trained or changed. The thresholds were specified in the Stage 3 protocol before this calculation.

**Replay geometry and sacrifice.** Every observed replay direction satisfied `||v||²=.25||g||²+.25||m||²+.5g·m`. Current-loss sacrifice is replay's post-update current loss minus the already recorded same-state unrestricted SGD shadow loss. The table averages within-run diagnostic summaries over the existing conditions/environments/initializations; correlations are descriptive, not pooled independent-observation inference.

| Stage 2 system | Mean current-loss sacrifice | Mean correlation with current gradient² | Mean correlation with current/history dot |
|---|---|---|---|
| original | 0.06659 | 0.67729 | -0.42631 |
| gated | 0.05561 | 0.61273 | -0.39207 |
| matching | 0.05133 | 0.63414 | -0.29298 |
| monolith | 0.03823 | -0.03597 | -0.38468 |


The population rows associate larger current gradients with larger sacrifice, consistent with a role for changed weighting. The monolith correlation differs. Memory direction, clipping, curvature and state also change, and there is no half-current-only randomized control. This exact energy identity cannot causally attribute nonlinear loss sacrifice to the .5 current-gradient coefficient. [All geometry rows](results/offline_stage2/replay_geometry.csv).

**Where A-GEM changes local interference.** Differences below are A-GEM minus SGD for sums over the fixed observed inactive-task probes. Initializations are averaged first. Each row averages 24 system/environment pairs from four Stage 2 systems and six environments; those pairs are dependent, not 24 new environments. The repeated acquisition rows are identical across conditions. Different phases have different numbers of observed steps; compare rules within a row, not the raw magnitudes across rows.

| Condition | Phase | Served damage change | Capability damage change | Positive transfer change | Lower served damage pairs |
|---|---|---|---|---|---|
| unchanged | B/C/D acquisition | -0.36395 | -0.33472 | -0.41363 | 21/24 |
| unchanged | Unchanged returns | -1.48814 | -1.45185 | -1.38419 | 24/24 |
| changed | B/C/D acquisition | -0.36395 | -0.33472 | -0.41363 | 21/24 |
| changed | Unchanged returns | -0.79764 | -0.66473 | -0.89571 | 23/24 |
| changed | Changed-A learning | -0.99565 | -0.78421 | -0.86717 | 22/24 |


Reduced local damage appears across acquisition, unchanged returns and changed-A learning, rather than exclusively in one phase. Positive transfer is also reduced. These local measurements do not guarantee better final retention: final capability and retrieval depend on the whole trajectory. [All phase/environment pairs with denominators](results/offline_stage2/agem_phase_environment_effects.csv).

**Capability can improve while serving worsens.** Three of 288 protected-versus-SGD environment/endpoint comparisons have this pattern; all three involve A-GEM. The table lists every flagged case, not only an illustrative example.

| Condition | Environment | System | Update | Endpoint | Served change | Best change |
|---|---|---|---|---|---|---|
| unchanged | 26005 | matching | agem | dormant_after_A | 0.08741 | -0.00561 |
| changed | 26012 | original | agem | zero_shot_unchanged | 0.04287 | -0.01609 |
| changed | 26012 | gated | agem | zero_shot_unchanged | 0.04325 | -0.01571 |


**Similar errors usually did not mean redundant competence.** Among 19,872 acquired inactive-task checkpoint records at t>=400, only 143 have an expert-error gap at most 5% of zero-predictor MSE. Of those 143 records, both experts meet the 25%, 50%, and 75% zero-predictor-error thresholds in 1.40%, 7.69%, and 22.38% of cases, respectively. These are prespecified operational thresholds, not universal skill certificates. Similar losses often describe two insufficiently competent experts.

**Historical ownership is usually, but not always, the best expert.** The stored historical protection owner has the minimum task-average probe error in 95.63% of those checkpoint records. The remaining cases show why ownership cannot be equated with verified retention responsibility. This pooled percentage counts correlated task/checkpoint observations; it is not an independent success rate or a handover guarantee. [Full ownership rows](results/offline_stage2/capability_ownership.csv) and [environment-level summaries and denominators](results/offline_stage2/ownership_by_environment.csv) preserve the heterogeneity. Responsibility transfer remains unimplemented.

## Resources and execution record

All configurations have 448 trainable parameters (3,584 numeric bytes), at most 128 stored examples, 14,368 allocated FIFO numeric bytes, and 19,000 recorded persistent-state numeric bytes including instrumentation. Python object/process overhead is separate. Native current gradients use 14,400 examples per conceptual trajectory; A-GEM adds historical gradients only where eligible. The table averages across the two conditions and all reporting runs. CPU includes observers/checkpoint storage, with the shared prefix amortized across ten arms; it is not deployment-only latency. Forward/gradient counts are learner-example work counters, not calibrated hardware FLOPs.

| Policy | Update | Native choices | Observer choices | Native forward examples | Native gradient examples | Observer forward examples | Observer gradient examples | CPU s |
|---|---|---|---|---|---|---|---|---|
| Gated continuous | sgd | 800 | 100 | 43200.0 | 14400.0 | 290935.3 | 15319.3 | 0.762 |
| Gated continuous | agem | 800 | 100 | 53986.0 | 25186.0 | 289440.0 | 13824.0 | 0.809 |
| Gated persistent | sgd | 80 | 820 | 43200.0 | 14400.0 | 290904.0 | 15288.0 | 0.757 |
| Gated persistent | agem | 80 | 820 | 53786.7 | 24986.7 | 289440.0 | 13824.0 | 0.810 |
| Competence continuous | sgd | 800 | 100 | 43200.0 | 14400.0 | 290908.0 | 15292.0 | 0.749 |
| Competence continuous | agem | 800 | 100 | 53692.3 | 24892.3 | 289440.0 | 13824.0 | 0.789 |
| Competence persistent | sgd | 80 | 820 | 43200.0 | 14400.0 | 290932.0 | 15316.0 | 0.749 |
| Competence persistent | agem | 80 | 820 | 53783.3 | 24983.3 | 289440.0 | 13824.0 | 0.798 |
| Matching | sgd | 800 | 100 | 43200.0 | 14400.0 | 291006.7 | 15390.7 | 0.785 |
| Matching | agem | 800 | 100 | 54398.7 | 25598.7 | 289440.0 | 13824.0 | 0.834 |


Persistence reduces native assignment decisions from 800 to 80, with the other 720 same-state choices counted as diagnostic work. The 100 forced prefix choices are also diagnostic. **It does not save 90% of model forwards**: all expert predictions remain needed for the inherited EMA feedback. Matching's assignment search and a two-way competence choice are not equal-cost operations simply because each is one decision. Timing and work counters are both supplied. Each run also records temporary-array bounds, trace/tape storage, and worker process peak RSS; RSS is a process-lifetime high-water mark, not isolated per-arm native memory.

Reporting used 48 cells, 432,000 conceptual and 388,800 unique computed commits, taking 380.891865 measured worker CPU-seconds. No reporting cell failed. At most two workers with one numerical thread each were used on the local CPU. The full charged ledger below includes development, tests, verification, analyses, the failed plot attempt, its repair, and a conservative 60-second allowance for small interactive delivery inspections outside individually timed jobs. Unused reservations for completed timed work are replaced by measured CPU; the conservative delivery allowance is retained in full.

| Work | Charged CPU seconds |
|---|---|
| tests | 7.152657 |
| test | 12.777947 |
| profile_coordinator | 0.024298 |
| profile | 7.464965 |
| preflight_coordinator | 0.034110 |
| preflight | 46.822248 |
| reporting_coordinator | 0.151620 |
| reporting | 380.891865 |
| verify | 9.022236 |
| analyze | 19.853840 |
| analyze_figures_only_fix | 10.149781 |
| offline | 4.370555 |
| delivery_saved_result_audit | 0.515276 |
| delivery_inspections_allowance | 60.000000 |
| Total | 559.231398 |


Total charge is below 7,200 CPU-seconds. The reporting verifier's earlier `cpu_charged_at_verification` includes its then-active 180-second reservation; use the completed ledger above for final consumption, not that transient number. [Budget ledger](results/budget_ledger.json) · [reporting execution manifest](results/reporting/manifest.json) · [full resource table](results/analysis/resources.csv).

**Packaging correction:** the first analysis stopped at figure 6 because its one-dimensional axes array was indexed as two-dimensional for a legend. That failure, its log, partial figures, numerical tables and CPU charge are retained. A separate delivery wrapper changes only that legend expression in memory; the locked source remains byte-identical. All eleven numerical CSVs from the failed attempt were verified byte-identical after repair. No statistical calculation, threshold, raw trajectory, seed or experimental source was altered. The [reproduction guide](REPRODUCE.md) uses the corrected entry point.

## Verification, limitations and stopping decision

The 121-test suite covers inherited mathematics, exact gated/matching baseline trajectories under both updates, competence reference behavior, causal prediction/memory, transitions, quality-gate timing, persistent identity permutations, independent-observer noninterference, and checkpoint resumption within a commitment. The reporting verifier checked all 480 identities, 32,640 finite trace arrays, raw/source hashes, FIFO contents/chronology, constraints, resource counts, common prefixes and recomputed metrics. The independent saved-table audit recomputed the 16 primary comparisons, four interactions and 1,152 guards. Eight PNG/PDF figure pairs were visually reviewed. Exact prior files and the archived root README are protected by hashes.

The positive result is a verified, inexpensive intervention that substantially controls assignment stability, plus clearer diagnostics of replay geometry and capability/ownership. It did not validate the proposed predictive mechanism. Small synthetic scope, fixed task labels, one interval, homogeneous learners, two initialization seeds, the shared acquisition and uncertain effects limit generalization. Failing a practical criterion or observing a wide interval is not proof of equivalence. Stage 3 contains no fresh monolith arm and supports no new population-versus-monolith claim. Historical real-data claims, the earlier M1–M6 closure and Stage 2 conclusions are unchanged.

**Decision:** retain matching as the working reference; preserve SGD/A-GEM as separately reported alternatives; regard selective reassessment and transferable responsibility only as untested future hypotheses. The current result does not justify a superior-algorithm paper, a novelty claim, a universal retention guarantee or GAUSE v5. Stage 3 is complete. Stage 4, affinity/interval sweeps, responsibility transfer, plasticity renewal, new routers and world-model/control experiments have not been started. Publication status is recorded in [PUBLICATION.md](PUBLICATION.md).

## Figure and artifact index

1. [Prediction and acquisition](figures/01_prediction_and_acquisition.png): cumulative trajectories and initial B/C/D learning.
2. [Primary contrasts](figures/02_primary_contrasts.png): all sixteen effects and unadjusted intervals.
3. [All environment effects](figures/03_environment_effects.png): twelve paired effects and pairing metadata, no environment omitted.
4. [Retention and capability](figures/04_retention_and_capability.png): served and best task-average endpoints.
5. [Stability and commitment cost](figures/05_stability_and_commitment_cost.png): switches, durations, hypothetical gate violations and same-state choices.
6. [Recovery](figures/06_recovery.png): first A return, current-target probe losses.
7. [Interactions](figures/07_interactions.png): persistence-by-protection effects.
8. [Resources](figures/08_resources.png): native decisions, gradient work and observed CPU.

Each figure also has a PDF counterpart. The [delivery manifest](DELIVERY_MANIFEST.json) hashes all Stage 3 deliverables and the current root README. [Raw reporting index](results/reporting/runs.jsonl) · [verification record](results/verification/reporting_verification.json) · [independent audit](results/verification/delivery_audit.json).
