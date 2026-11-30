# Offline capability and redundancy analysis

**Observed evidence, not a handover experiment.** The source is the archived Stage 2/3 reporting corpus at commit `5e44e0c`. The [analysis plan](ANALYSIS_PLAN.md) preceded calculations. Full tables and individual records are under [results](results/).

## Corpus and units

Stage 2: 216 population trajectories, six environments, 8,856 deduplicated snapshots. Stage 3: 480 trajectories, twelve separate environments, 19,680 snapshots. Excluded Stage 2 monoliths cannot transfer an obligation to a second expert. Full saved parameter states at visit updates 0,1,5,20,50,100 permit read-only reconstruction; no optimization replay fills the gaps. Deduplicate repeated boundary states, retain t≥100; t=900 is included in capability tables but has no next learning update.

The principal subset is matching with SGD/A-GEM: 48 Stage 2 and 96 Stage 3 trajectories. All 696 trajectories supply contextual capability tables; gradient and causal-verification diagnostics use only these 144 working-reference trajectories. Neither checkpoints nor initializations are independent environments. Conditions, updates and stages remain separate in tables. [Per-environment capability counts](results/tables/capability_by_environment.csv) include zero-redundancy environments.

## Correcting the similarity screen

The original 19,872 records and 143 similar-error records reproduce exactly. Among those 143, only **2 / 11 / 32** have both experts adequate at the .25 / .50 / .75 thresholds. Conversely, unequal experts can both be adequate. The new analysis therefore classifies adequacy first, without requiring similar errors. “No adequate expert” is the sum of the two inadequate columns, not a sixth disjoint category.

At .50 across all population arms, the new deduplicated Stage 2 inactive-current-capability table contains 25 similar-adequate, **193 unequal-adequate**, 18,742 unique, 132 similar-inadequate and 4,236 unequal-inadequate records (23,328 total). Stage 3 has 3, **24**, 38,830, 374 and 12,609 respectively (51,840 total). These use a different window/deduplication from the legacy 19,872 denominator. See [all-arm table](results/tables/all_arm_context.csv); arms are not pooled for efficacy claims.

## Working-reference threshold sensitivity

Adequacy is independent probe MSE ≤ the stated fraction of independent zero-predictor MSE. Similarity is loss gap ≤.05 of the zero baseline. All rows below describe acquired **inactive current-version** capabilities. They exclude old A after drift, reported separately below.

| Stage | Update | Returns | Threshold | Records | Similar adequate | Unequal adequate | Unique | Similar inadequate | Unequal inadequate |
|---|---|---|---|---|---|---|---|---|---|
| stage2 | agem | changed | 0.25 | 1296 | 1 | 0 | 587 | 10 | 698 |
| stage2 | agem | changed | 0.5 | 1296 | 2 | 3 | 1006 | 9 | 276 |
| stage2 | agem | changed | 0.75 | 1296 | 4 | 26 | 1054 | 7 | 205 |
| stage2 | agem | unchanged | 0.25 | 1296 | 2 | 0 | 716 | 6 | 572 |
| stage2 | agem | unchanged | 0.5 | 1296 | 2 | 4 | 1204 | 6 | 80 |
| stage2 | agem | unchanged | 0.75 | 1296 | 3 | 26 | 1225 | 5 | 37 |
| stage2 | sgd | changed | 0.25 | 1296 | 1 | 0 | 564 | 15 | 716 |
| stage2 | sgd | changed | 0.5 | 1296 | 1 | 3 | 955 | 15 | 322 |
| stage2 | sgd | changed | 0.75 | 1296 | 3 | 16 | 1036 | 13 | 228 |
| stage2 | sgd | unchanged | 0.25 | 1296 | 2 | 0 | 678 | 7 | 609 |
| stage2 | sgd | unchanged | 0.5 | 1296 | 3 | 3 | 1137 | 6 | 147 |
| stage2 | sgd | unchanged | 0.75 | 1296 | 7 | 12 | 1227 | 2 | 48 |
| stage3 | agem | changed | 0.25 | 2592 | 0 | 0 | 1263 | 10 | 1319 |
| stage3 | agem | changed | 0.5 | 2592 | 0 | 0 | 1991 | 10 | 591 |
| stage3 | agem | changed | 0.75 | 2592 | 0 | 0 | 2167 | 10 | 415 |
| stage3 | agem | unchanged | 0.25 | 2592 | 0 | 0 | 1537 | 0 | 1055 |
| stage3 | agem | unchanged | 0.5 | 2592 | 0 | 0 | 2399 | 0 | 193 |
| stage3 | agem | unchanged | 0.75 | 2592 | 0 | 0 | 2505 | 0 | 87 |
| stage3 | sgd | changed | 0.25 | 2592 | 0 | 0 | 1192 | 20 | 1380 |
| stage3 | sgd | changed | 0.5 | 2592 | 0 | 0 | 1929 | 20 | 643 |
| stage3 | sgd | changed | 0.75 | 2592 | 0 | 0 | 2105 | 20 | 467 |
| stage3 | sgd | unchanged | 0.25 | 2592 | 0 | 0 | 1430 | 0 | 1162 |
| stage3 | sgd | unchanged | 0.5 | 2592 | 0 | 0 | 2333 | 0 | 259 |
| stage3 | sgd | unchanged | 0.75 | 2592 | 0 | 0 | 2482 | 0 | 110 |


![Coverage](figures/capability_coverage.png)

Matching + A-GEM has 11/2,592 both-adequate records at .50 in Stage 2 and 0/5,184 in Stage 3. Even at .75, the counts are 59/2,592 and 0/5,184. Matching + SGD also has zero Stage 3 redundancy at every tested threshold. Every positive matching redundancy episode in Stage 2 occurs in **one environment (26005), one initialization (6402)**. This concentration rules out treating many repeated positive checkpoints as broad support.

![Environment-level sensitivity](figures/redundancy_by_environment.png)

## Absolute, relative and joint alternatives

At .50, relative means alternate loss ≤ incumbent loss + max(.01,.1×incumbent loss); joint additionally requires absolute adequacy. These alternate counts do not require the incumbent to be adequate. An incompetent owner with an adequate alternate is an owner-repair case, not proof of redundant-protection release. The final opportunity analysis requires both adequate.

| Stage | Update | Returns | Records | Owner adequate | Alternate absolute | Alternate relative | Alternate joint | Retained, not retrieved | Owner needed next 100 |
|---|---|---|---|---|---|---|---|---|---|
| stage2 | agem | changed | 1296 | 1005 | 11 | 70 | 8 | 17 | 625 |
| stage2 | agem | unchanged | 1296 | 1202 | 14 | 35 | 10 | 18 | 626 |
| stage2 | sgd | changed | 1296 | 952 | 11 | 140 | 8 | 7 | 624 |
| stage2 | sgd | unchanged | 1296 | 1136 | 13 | 45 | 10 | 7 | 626 |
| stage3 | agem | changed | 2592 | 1991 | 0 | 43 | 0 | 0 | 1265 |
| stage3 | agem | unchanged | 2592 | 2399 | 0 | 12 | 0 | 0 | 1265 |
| stage3 | sgd | changed | 2592 | 1929 | 0 | 107 | 0 | 0 | 1265 |
| stage3 | sgd | unchanged | 2592 | 2333 | 0 | 12 | 0 | 0 | 1265 |


Relative-only acceptability can hold when both experts are poor. For example, Stage 3 matching + A-GEM has 12/43 relative alternatives in unchanged/changed returns, but zero absolutely adequate alternatives. Conversely, an absolutely adequate alternative can be too much worse than a strong incumbent. Neither criterion alone establishes a useful handover.

“Owner needed next 100” is a retrospective future-trace label, never a manager input. General retained-but-unretrieved means some adequate expert exists but the historical EMA winner is inadequate. The audit found **zero EMA ties across all 110,316 analyzed known-capability records**; unique, realized and all-tie-safe retrieval therefore agree here. With ties in a future corpus, all tied winners being adequate would suffice for reliable capability retrieval, whereas a handover to a specific receiver still requires unique receiver selection. The scan's unique-server field must not be generalized without that distinction.

## Duration and distribution

| Stage | Update | Returns | Threshold | Episodes | Environments | Median sampled span | Max span | Max gap |
|---|---|---|---|---|---|---|---|---|
| stage2 | agem | changed | 0.25 | 1 | 1 | 0.0 | 0 | 0 |
| stage2 | agem | changed | 0.5 | 3 | 1 | 1.0 | 1 | 1 |
| stage2 | agem | changed | 0.75 | 5 | 1 | 30.0 | 485 | 150 |
| stage2 | agem | unchanged | 0.25 | 1 | 1 | 1.0 | 1 | 1 |
| stage2 | agem | unchanged | 0.5 | 2 | 1 | 5.0 | 5 | 4 |
| stage2 | agem | unchanged | 0.75 | 5 | 1 | 85.0 | 220 | 50 |
| stage2 | sgd | changed | 0.25 | 1 | 1 | 0.0 | 0 | 0 |
| stage2 | sgd | changed | 0.5 | 2 | 1 | 1.0 | 1 | 1 |
| stage2 | sgd | changed | 0.75 | 8 | 1 | 15.5 | 96 | 50 |
| stage2 | sgd | unchanged | 0.25 | 1 | 1 | 1.0 | 1 | 1 |
| stage2 | sgd | unchanged | 0.5 | 2 | 1 | 5.0 | 5 | 4 |
| stage2 | sgd | unchanged | 0.75 | 6 | 1 | 30.0 | 96 | 50 |


No Stage 3 matching episode exists, so no Stage 3 row appears above. Spans are distances between consecutive **observed positive inactive checkpoints**, not certified continuous intervals. At .50 Stage 2 A-GEM spans are at most five updates (unchanged) and one update (changed). At .75 one changed-return episode spans 485 updates but includes a 150-update observation gap. Active-task periods are omitted; capability can fail during the gaps. Censoring, isolated points and exact endpoints are preserved in [episode records](results/stage2/episodes.csv.gz) and [summary](results/tables/episode_summary.csv).

## Old A is a separate capability

At .50 after changed-A data have been observed:

| Stage | Update | Old-A records after drift | Any adequate | Both adequate | Owner adequate | Retained, not retrieved |
|---|---|---|---|---|---|---|
| stage2 | agem | 300 | 67 | 0 | 67 | 0 |
| stage2 | sgd | 300 | 83 | 0 | 83 | 0 |
| stage3 | agem | 600 | 131 | 0 | 131 | 3 |
| stage3 | sgd | 600 | 112 | 0 | 112 | 1 |


These old-version measurements include all eligible saved times after drift, including current-A visits, so their denominators differ from inactive-current tables. The four-label FIFO/EMA cannot preserve evidence and retrieve two unobserved versions automatically. An old-A loss is evaluated with the old-A probe, never silently replaced by new-A accuracy. Capability may remain in weights even after its verification data have been overwritten. See [causal analysis](CAUSAL_VERIFICATION.md) and [mathematical version limitation](MATHEMATICS.md).

**Interpretation:** the earlier similarity test understated some adequate redundancy, but correcting it does not reveal broadly available substitutes under matching. This is evidence about saved states in a small synthetic benchmark, not proof that fixed populations cannot benefit from transferable responsibility in other tasks.
