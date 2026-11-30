# Causal verification feasibility

**Offline assessment of fixed saved models; not a deployed verifier.** Use only previously observed quality-assessment examples (qz/qy), strictly before t. Replay gradients use separate training examples (z/y). Independent probes (ez/ey) are used solely to diagnose agreement; their finite means are reference measurements, not known population risks. [Implementation](scan.py), [raw verification records](results/stage2/verification.csv.gz), [all summary cells](results/tables/verification_summary.csv).

## Budgeted data and threshold reference

Assess FIFO sizes 8, 16 and 24 per task, corresponding to hypothetical replay/assessment splits 24/8, 16/16 and 8/24 within 32 example slots/task. All models were actually trained with the historical 32 replay slots; these evaluations do **not** establish the effect of training with a smaller replay budget. A causal zero baseline uses the first 64 observed quality targets' squared sum/count, frozen thereafter. No independent-probe normalization enters a candidate decision.

These offline diagnostics compare stored samples; they do not introduce an online buffer into the historical algorithms. A prospective manager also needs metadata bytes. The [conditional protocol](STAGE4B_CONDITIONAL_PROTOCOL.md) proposes 14 replay +16 assessment per label and a 768-byte ledger, paid from eight vacated example slots. Its exact training effect remains untested. No buffer-size policy was selected by maximizing successful transfers.

## Agreement and errors at the central threshold

The following table covers matching + A-GEM on inactive current-version capabilities at .50. SGD and all thresholds are retained in CSV. A false alternate declaration passes the causal absolute threshold but fails the independent reference threshold. A missed true alternate fails causal assessment despite passing the reference. False redundancy means both causally adequate but fewer than two independently adequate.

| Stage | Returns | Assessment n | Checks | Declared alternate | False declarations | True alternate | Missed true | Declared redundant | False redundancy | Mean normalized loss error |
|---|---|---|---|---|---|---|---|---|---|---|
| stage2 | changed | 16 | 1296 | 17 | 8 | 11 | 2 | 12 | 8 | 0.348 |
| stage2 | changed | 24 | 1296 | 18 | 9 | 11 | 2 | 16 | 11 | 0.276 |
| stage2 | changed | 8 | 1296 | 58 | 47 | 11 | 0 | 42 | 38 | 0.422 |
| stage2 | unchanged | 16 | 1296 | 20 | 9 | 14 | 3 | 14 | 8 | 0.326 |
| stage2 | unchanged | 24 | 1296 | 25 | 12 | 14 | 1 | 22 | 16 | 0.268 |
| stage2 | unchanged | 8 | 1296 | 64 | 52 | 14 | 2 | 52 | 46 | 0.396 |
| stage3 | changed | 16 | 2592 | 0 | 0 | 0 | 0 | 0 | 0 | 0.342 |
| stage3 | changed | 24 | 2592 | 0 | 0 | 0 | 0 | 0 | 0 | 0.286 |
| stage3 | changed | 8 | 2592 | 76 | 76 | 0 | 0 | 58 | 58 | 0.429 |
| stage3 | unchanged | 16 | 2592 | 0 | 0 | 0 | 0 | 0 | 0 | 0.325 |
| stage3 | unchanged | 24 | 2592 | 0 | 0 | 0 | 0 | 0 | 0 | 0.271 |
| stage3 | unchanged | 8 | 2592 | 51 | 51 | 0 | 0 | 49 | 49 | 0.405 |


For example, Stage 2 with 16 examples has **17 false out of 37 declared substitutes**, and misses **5 of 25** independently adequate substitutes, combining the two conditions only for these descriptive counts. It declares redundancy 26 times, of which 16 are false. Stage 3's zero declarations at sizes 16 and 24 have an **undefined false-declaration fraction**, not proof of perfect verification: there are also no true adequate substitutes at this threshold. With eight examples Stage 3 makes 127 alternate declarations, all false.

At .75 and n=16, Stage 3 A-GEM makes 136 substitute declarations and every one fails independent adequacy. None also passes the release/retrieval gates to become a causal handover candidate. Zero executed candidates therefore cannot validate verifier safety. Increasing n reduces average normalized loss-estimation error here, but decision errors near a threshold need not improve monotonically. All size sensitivities are reported, including the less favorable 24-example Stage 2 false-declaration counts.

![False declarations](figures/causal_false_substitutes.png)

## Scale uncertainty, age, reuse and drift

Two discrepancies are separated in the raw records: loss estimation and uncertainty in the zero-predictor reference. `both_independent_same_epsilon` applies the causal ε to independent probe losses; `both_independent` applies the independent baseline. At .50/n=16 Stage 2 A-GEM has 16 false redundancy declarations under either comparison. Thus those errors cannot be removed merely by changing the baseline scale. All same-ε false/missed counts remain in the [summary](results/tables/verification_summary.csv).

Inactive buffers can be 300 updates old. [Age-stratified tables](results/tables/verification_age.csv) report 0–9, 10–99 and 100+ update bins; they do not treat age as a randomized cause. The same stored buffer is assessed up to 16 times in an unchanged run and 30 in a changed run in this analysis. The latter includes separate old/new-A diagnostic comparisons of the same task-label evidence. These are analysis query counts, not a prospective independent-sample count or the proposed ten-update schedule.

Old A exposes a more fundamental problem. At t=401 a 24-example A buffer mixes 8 old and 16 changed examples; at t=402 all historical 32-slot A evidence can have been replaced. The frozen zero reference still describes initial A while the FIFO describes new A. A manager cannot call the resulting assessment verification of the old capability. The [old-A verification table](results/tables/old_A_verification.csv) preserves those intentionally mismatched diagnostics rather than feeding a hidden version label to the manager. At .50/n=16, mean normalized error for old A is about .799 in Stage 2 A-GEM and .929 in Stage 3 A-GEM; this is a version-evidence failure, not merely finite-sample noise.

## What is and is not established

The evidence supports implementing explicit `uncertain`, `uncovered` and `version_unverifiable` statuses **in a future approved design**. It does not establish an accurate prospective verifier, a high-confidence safety certificate, or a preferred sample count. Repeated adaptive inspection, shared model history and unbounded squared loss invalidate a naive independent-binomial or Hoeffding certificate. Margins, cooldowns and repeated passes are operational choices that need their own assessment.

Independent environments remain six and twelve, not the thousands of assessment rows. Causal classification error here is descriptive. The stronger claim that a verifier preserves coverage after it changes training would require new learning trajectories, which Stage 4A did not run.
