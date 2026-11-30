"""Render findings from verified descriptive tables; no experiment execution."""
from .common import *


def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n|'+ '|'.join('---' for _ in headers)+'|\n'+''.join('| '+' | '.join(str(v) for v in row)+' |\n' for row in rows)


def main():
    d=read(BASE/'aggregate.json');v=read(BASE/'verification.json')
    def selected(name,**criteria):return [r for r in d[name] if all(str(r[k])==str(x) for k,x in criteria.items())]
    def write(name,text): (HERE/name).write_text(text)
    caprows=[]
    for r in d['capability']:
        caprows.append([r['stage'],r['rule'],r['condition'],r['threshold'],r['records'],*[r.get(k,0) for k in ('similar_adequate','unequal_adequate','unique','similar_inadequate','unequal_inadequate')]])
    captable=table(['Stage','Update','Returns','Threshold','Records','Similar adequate','Unequal adequate','Unique','Similar inadequate','Unequal inadequate'],caprows)
    relative=table(['Stage','Update','Returns','Records','Owner adequate','Alternate absolute','Alternate relative','Alternate joint','Retained, not retrieved','Owner needed next 100'],
        [[r['stage'],r['rule'],r['condition'],r['records'],r['owner_adequate'],r['alternate_adequate'],r['relative_substitute'],r['joint_substitute'],r['retained_unretrieved'],r['incumbent_needed_next100']] for r in selected('capability',threshold=.5)])
    episodes=table(['Stage','Update','Returns','Threshold','Episodes','Environments','Median sampled span','Max span','Max gap'],
        [[r['stage'],r['rule'],r['condition'],r['threshold'],r['episodes'],r['environments'],r['median_span'],r['maximum_span'],r['maximum_sampling_gap']] for r in d['episodes']])
    old=table(['Stage','Update','Old-A records after drift','Any adequate','Both adequate','Owner adequate','Retained, not retrieved'],
        [[r['stage'],r['rule'],r['records'],r['any_adequate'],r['both_adequate'],r['owner_adequate'],r['retained_unretrieved']] for r in selected('old_A',threshold=.5)])
    write('OFFLINE_REDUNDANCY.md',f'''# Offline capability and redundancy analysis

**Observed evidence, not a handover experiment.** The source is the archived Stage 2/3 reporting corpus at commit `5e44e0c`. The [analysis plan](ANALYSIS_PLAN.md) preceded calculations. Full tables and individual records are under [results](results/).

## Corpus and units

Stage 2: 216 population trajectories, six environments, 8,856 deduplicated snapshots. Stage 3: 480 trajectories, twelve separate environments, 19,680 snapshots. Excluded Stage 2 monoliths cannot transfer an obligation to a second expert. Full saved parameter states at visit updates 0,1,5,20,50,100 permit read-only reconstruction; no optimization replay fills the gaps. Deduplicate repeated boundary states, retain t≥100; t=900 is included in capability tables but has no next learning update.

The principal subset is matching with SGD/A-GEM: 48 Stage 2 and 96 Stage 3 trajectories. All 696 trajectories supply contextual capability tables; gradient and causal-verification diagnostics use only these 144 working-reference trajectories. Neither checkpoints nor initializations are independent environments. Conditions, updates and stages remain separate in tables. [Per-environment capability counts](results/tables/capability_by_environment.csv) include zero-redundancy environments.

## Correcting the similarity screen

The original 19,872 records and 143 similar-error records reproduce exactly. Among those 143, only **2 / 11 / 32** have both experts adequate at the .25 / .50 / .75 thresholds. Conversely, unequal experts can both be adequate. The new analysis therefore classifies adequacy first, without requiring similar errors. “No adequate expert” is the sum of the two inadequate columns, not a sixth disjoint category.

At .50 across all population arms, the new deduplicated Stage 2 inactive-current-capability table contains 25 similar-adequate, **193 unequal-adequate**, 18,742 unique, 132 similar-inadequate and 4,236 unequal-inadequate records (23,328 total). Stage 3 has 3, **24**, 38,830, 374 and 12,609 respectively (51,840 total). These use a different window/deduplication from the legacy 19,872 denominator. See [all-arm table](results/tables/all_arm_context.csv); arms are not pooled for efficacy claims.

## Working-reference threshold sensitivity

Adequacy is independent probe MSE ≤ the stated fraction of independent zero-predictor MSE. Similarity is loss gap ≤.05 of the zero baseline. All rows below describe acquired **inactive current-version** capabilities. They exclude old A after drift, reported separately below.

{captable}

![Coverage](figures/capability_coverage.png)

Matching + A-GEM has 11/2,592 both-adequate records at .50 in Stage 2 and 0/5,184 in Stage 3. Even at .75, the counts are 59/2,592 and 0/5,184. Matching + SGD also has zero Stage 3 redundancy at every tested threshold. Every positive matching redundancy episode in Stage 2 occurs in **one environment (26005), one initialization (6402)**. This concentration rules out treating many repeated positive checkpoints as broad support.

![Environment-level sensitivity](figures/redundancy_by_environment.png)

## Absolute, relative and joint alternatives

At .50, relative means alternate loss ≤ incumbent loss + max(.01,.1×incumbent loss); joint additionally requires absolute adequacy. These alternate counts do not require the incumbent to be adequate. An incompetent owner with an adequate alternate is an owner-repair case, not proof of redundant-protection release. The final opportunity analysis requires both adequate.

{relative}

Relative-only acceptability can hold when both experts are poor. For example, Stage 3 matching + A-GEM has 12/43 relative alternatives in unchanged/changed returns, but zero absolutely adequate alternatives. Conversely, an absolutely adequate alternative can be too much worse than a strong incumbent. Neither criterion alone establishes a useful handover.

“Owner needed next 100” is a retrospective future-trace label, never a manager input. General retained-but-unretrieved means some adequate expert exists but the historical EMA winner is inadequate. The audit found **zero EMA ties across all 110,316 analyzed known-capability records**; unique, realized and all-tie-safe retrieval therefore agree here. With ties in a future corpus, all tied winners being adequate would suffice for reliable capability retrieval, whereas a handover to a specific receiver still requires unique receiver selection. The scan's unique-server field must not be generalized without that distinction.

## Duration and distribution

{episodes}

No Stage 3 matching episode exists, so no Stage 3 row appears above. Spans are distances between consecutive **observed positive inactive checkpoints**, not certified continuous intervals. At .50 Stage 2 A-GEM spans are at most five updates (unchanged) and one update (changed). At .75 one changed-return episode spans 485 updates but includes a 150-update observation gap. Active-task periods are omitted; capability can fail during the gaps. Censoring, isolated points and exact endpoints are preserved in [episode records](results/stage2/episodes.csv.gz) and [summary](results/tables/episode_summary.csv).

## Old A is a separate capability

At .50 after changed-A data have been observed:

{old}

These old-version measurements include all eligible saved times after drift, including current-A visits, so their denominators differ from inactive-current tables. The four-label FIFO/EMA cannot preserve evidence and retrieve two unobserved versions automatically. An old-A loss is evaluated with the old-A probe, never silently replaced by new-A accuracy. Capability may remain in weights even after its verification data have been overwritten. See [causal analysis](CAUSAL_VERIFICATION.md) and [mathematical version limitation](MATHEMATICS.md).

**Interpretation:** the earlier similarity test understated some adequate redundancy, but correcting it does not reveal broadly available substitutes under matching. This is evidence about saved states in a small synthetic benchmark, not proof that fixed populations cannot benefit from transferable responsibility in other tasks.
''')
    vrows=[]
    for r in selected('verification',rule='agem',threshold=.5):
        vrows.append([r['stage'],r['condition'],r['assessment_capacity'],r['records'],r['alternate_estimated'],r['false_substitute'],r['alternate_independent'],r['missed_substitute'],r['both_estimated'],r['false_redundancy'],f"{r['sum_absolute_loss_ratio_error']/r['records']:.3f}"])
    vtable=table(['Stage','Returns','Assessment n','Checks','Declared alternate','False declarations','True alternate','Missed true','Declared redundant','False redundancy','Mean normalized loss error'],vrows)
    write('CAUSAL_VERIFICATION.md',f'''# Causal verification feasibility

**Offline assessment of fixed saved models; not a deployed verifier.** Use only previously observed quality-assessment examples (qz/qy), strictly before t. Replay gradients use separate training examples (z/y). Independent probes (ez/ey) are used solely to diagnose agreement; their finite means are reference measurements, not known population risks. [Implementation](scan.py), [raw verification records](results/stage2/verification.csv.gz), [all summary cells](results/tables/verification_summary.csv).

## Budgeted data and threshold reference

Assess FIFO sizes 8, 16 and 24 per task, corresponding to hypothetical replay/assessment splits 24/8, 16/16 and 8/24 within 32 example slots/task. All models were actually trained with the historical 32 replay slots; these evaluations do **not** establish the effect of training with a smaller replay budget. A causal zero baseline uses the first 64 observed quality targets' squared sum/count, frozen thereafter. No independent-probe normalization enters a candidate decision.

These offline diagnostics compare stored samples; they do not introduce an online buffer into the historical algorithms. A prospective manager also needs metadata bytes. The [conditional protocol](STAGE4B_CONDITIONAL_PROTOCOL.md) proposes 14 replay +16 assessment per label and a 768-byte ledger, paid from eight vacated example slots. Its exact training effect remains untested. No buffer-size policy was selected by maximizing successful transfers.

## Agreement and errors at the central threshold

The following table covers matching + A-GEM on inactive current-version capabilities at .50. SGD and all thresholds are retained in CSV. A false alternate declaration passes the causal absolute threshold but fails the independent reference threshold. A missed true alternate fails causal assessment despite passing the reference. False redundancy means both causally adequate but fewer than two independently adequate.

{vtable}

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
''')
    grows=[]
    for r in selected('opportunities',threshold=.5):
        grows.append([r['stage'],r['rule'],r['condition'],r['capacity'],r['obligations'],r['meaningful_release'],r['negative_release_gain'],r['receiving_expert_bottleneck'],r['both_adequate'],r['absolute_with_relief'],r['evaluator_actionable'],r['causal_candidate']])
    gtable=table(['Stage','Update','Returns','Replay slots','Obligations','Relief ≥.01','Removal hurts','Receiver cost ≥.01','Both adequate','Adequate + relief','Full opportunity','Causal candidate'],grows)
    write('LEARNING_FREEDOM.md',f'''# Protection constraints and learning freedom

**Read-only same-state calculations.** Matching SGD/A-GEM supplies 5,760 saved snapshots with a next minibatch (1,920 Stage 2; 3,840 Stage 3). Recorded model parameters are read-only and checked for mutation. The actual next training minibatch, historical owner and original replay random tape reconstruct the observed gradients; norms and memory-gradient dot products match saved traces wherever recorded. No trial parameter vector or optimization trajectory is committed.

For current raw gradient g, inherited projected/clipped directions v_with and v_without define normalized release value gᵀ(v_without−v_with)/||g||², with zero when g=0. “Meaningful” means ≥.01, fixed before the scans; it is a first-order diagnostic scale, not a 1% prediction-MSE guarantee. The protection set contains inactive tasks owned by the current learner. Removing one obligation changes the inherited sampling set. A second calculation averages full per-task FIFO gradients to separate this effect from sample reallocation. Capacity 32 reconstructs historical memory; capacity 16 is a same-state replay/assessment sensitivity, not a differently trained model.

## Central-threshold results

{gtable}

The table repeats geometric counts across thresholds only in the raw files; there is one geometric check per state/obligation/capacity, not three independent experiments. SGD rows apply hypothetical A-GEM directions to SGD-trained states, and should not be described as observed protection benefits.

At replay capacity 16, Stage 3 A-GEM release offers ≥.01 descent relief in 312/841 unchanged and 337/841 changed checks. Yet none has an adequate alternate. Stage 2 A-GEM has 140/424 and 172/423 relief checks, but at .50 no overlap with two adequate experts. At .75 there is one absolute-adequacy-plus-relief case per condition, both blocked by receiver retrieval. The complete joint criterion finds **zero opportunities across all three thresholds, both capacities, both update references and all eighteen environments**. This statement concerns sampled states only; intervening unsaved states were not reconstructed by training.

![Opportunity filters](figures/opportunity_filters.png)

## Receiving costs and aggregate geometry

Receiver cost compares its same-current-minibatch projected direction before/after adding the obligation, normalized by that receiver's gradient norm squared. This asks what learning restriction could move to the other expert; it does not predict its future assigned tasks. At capacity 16, A-GEM has receiver added cost ≥.01 in 74/847 Stage 2 and 96/1,682 Stage 3 checks. None is an executed or fully eligible handover, so these are general bottleneck diagnostics.

Removing an A-GEM obligation worsens donor descent in 11/847 Stage 2 and 4/1,682 Stage 3 A-GEM checks at capacity 16. This is consistent with rotating an aggregate halfspace, not evidence against the individual-constraint set-inclusion theorem. [Mathematics](MATHEMATICS.md) supplies explicit examples. No negative remaining-task dots were found in this capacity-16 A-GEM table after removal; multiple-obligation states are sparse (30 and 12 respectively), so that observation is not a guarantee. [Full geometric quantiles](results/tables/geometry_summary.csv) and task-mean sensitivities remain available.

## Opportunity definition and phases

A full opportunity requires the actual current learning recipient to be the incumbent of a different inactive task, both experts adequate, acceptable receiver-relative loss, useful release and unique EMA retrieval of the receiver. Causal verification is then reported separately. Owner-repair and weak relative-only alternatives do not count as release of redundant protection. An absolute-only sensitivity still finds no retrievable useful release in matching + A-GEM at the loosest threshold with capacity 16.

[Per-environment counts](results/tables/opportunity_by_environment.csv) retain every zero environment. [Phase counts](results/tables/opportunity_by_phase.csv) separate acquisition, unchanged returns and changed-A adaptation. Full opportunities are zero in every phase, hence their observed duration is zero. Nonzero redundancy episodes and their sampling gaps are described in [capability analysis](OFFLINE_REDUNDANCY.md); they must not be relabeled as transfer-opportunity durations.

**Interpretation:** constraints really can restrict local learning, but the available backup, release value and retrieval conditions do not coincide here. Reducing projection alone is not evidence of improved continual learning. The natural mathematical next question—paying to create a backup—would be active migration, with different costs and established consolidation prior art; it remains unimplemented and unauthorized.
''')
    reporttable=table(['Matching + A-GEM','Stage 2: six environments','Stage 3: twelve environments'],[
        ['Inactive current-capability records per threshold','2,592','5,184'],
        ['Both adequate at .25','3','0'],['Both adequate at .50','11','0'],['Both adequate at .75','59','0'],
        ['Environments with any adequate redundancy','1 / 6','0 / 12'],
        ['Owner learning another task: obligation checks (16 replay)','847','1,682'],
        ['Checks with normalized descent relief ≥.01','312','649'],
        ['Adequate + relief at .75','2','0'],['Also retrievable at .75','0','0'],
        ['Full joint opportunities, any threshold/capacity','0','0']])
    write('REPORT.md',f'''# Stage 4A final report: population-aware retention responsibility

**Completed offline analysis — 30 November 2026. Stage 4B has not started.**

**Independent recommendation: do not launch passive responsibility-transfer experiments on the current benchmark.** The idea is mathematically coherent under suitable competence and independence assumptions, but the saved matching populations almost never offer a backup when a protection obligation is costly. No sampled case passes the complete competence, release-value and unchanged-server retrieval requirements. Causal verification and task-version evidence introduce additional unresolved limits.

## What was done

Preserved the [directive](USER_STAGE4A_DIRECTIVE.md), prior README and hashes of 7,053 prior files. Inspected **696 existing population trajectories**: 216 Stage 2 and 480 Stage 3, across six and twelve distinct environments respectively. Analyzed 28,536 deduplicated parameter snapshots, including 5,760 next-batch snapshots from the 144 matching SGD/A-GEM trajectories for read-only gradient counterfactuals. **Zero new training trajectories, zero committed parameter updates, zero handovers.** No allocator, update rule, server or historical artifact was modified.

The [analysis plan](ANALYSIS_PLAN.md) and scientific source lock preceded full calculations. The [independent audit](results/verification.json) recomputed 1,392 saved evaluator matrices, checked input/source hashes, reconstructed the earlier similarity result and checked raw-to-summary consistency. Eleven offline tests pass; they use vectors and saved snapshots, not new neural training. Resource use remains far below the two-CPU-hour ceiling; see the live [ledger](results/budget_ledger.json) and [accounting](RESOURCES.md).

## Findings

{reporttable}

Counts combine return conditions only descriptively; detailed reports keep them separate and include SGD, all thresholds, memory sensitivities, zero environments and other historical arms. Records are not independent replications. All positive matching redundancy occurs in one Stage 2 environment and initialization. No conclusion about unsaved intervening states is claimed.

1. **The redundancy correction matters.** Equal errors were the wrong prerequisite. Across all Stage 2 population arms at .50 there are 193 unequal-adequate versus 25 similar-adequate records in the new deduplicated table. The legacy 143-of-19,872 count reproduces, but only 11 of those 143 are both adequate at .50. Correcting that screen still yields very little useful matching redundancy. [Capability analysis and duration](OFFLINE_REDUNDANCY.md).
2. **Protection can cost learning freedom, without creating a transfer opportunity.** Releasing an obligation often improves the current first-order direction; the expert that could take over is generally inadequate. At .75 two Stage 2 A-GEM checks have adequate copies and useful release, but EMA does not retrieve the receiver. These facts support separating capability, allocation, protection and serving. [Gradient analysis](LEARNING_FREEDOM.md).
3. **A small causal buffer is not a certificate.** At .50/n=16, Stage 2 A-GEM makes 37 alternate-adequacy declarations, 17 false against independent probes, and misses 5 of 25 true alternatives. At .75 Stage 3 makes 136 false declarations with no true alternate. Zero full candidates prevents a transfer trial here; it does not establish safety. [Causal verification](CAUSAL_VERIFICATION.md).
4. **The mathematical distinction is essential.** Removing an individual constraint enlarges an intersection of halfspaces. Removing a task from A-GEM can rotate the aggregate halfspace and worsen learning. Receiver bottlenecks, noisy verification and stale routing can defeat a seemingly safe transfer. Six explicit counterexamples and the finite-step limitation are provided. [Mathematics](MATHEMATICS.md).
5. **Versioned retention is not implemented by task-label memory.** Changed-A refresh can erase old-A evidence while old capability is still required. One EMA column cannot retrieve two conflicting versions without observable context. Drift must not silently retire the old obligation. [Handover/version contract](HANDOVER.md).

![Offline opportunity filters](figures/opportunity_filters.png)

## Architectural and publication assessment

Keep matching as the working allocator, A-GEM provisional and SGD as reference. The current historical baseline protects an inactive task only in its recorded owner; it does **not** protect every task in every expert. A comparison against uniform protection alone would test a weaker baseline and would not establish the value of transfer.

Before a future transfer study, the architecture needs an explicit capability/uncertainty ledger, an equal-budget assessment partition, version-consistent evidence, a retrievability contract and coordinated establish-before-release transitions. These are design requirements, **not changes implemented in Stage 4A**. The current fixed server can remain a deliberate constraint; if it blocks transfer, report that failure rather than silently replacing it.

The [targeted literature review](LITERATURE.md) covers fifteen central methods, including PRISM, SAME, SEED, CP-MoE, GRAPA, HAT, R²MoE, consolidation and interference-aware routing. Expert-specific protection, role separation and redundancy-based capacity reclamation already have substantial prior art. The full ECCV method and GRAPA comparison remain incomplete. The precise proposed contract is not established as novel, and the evidence does not validate a superior algorithm. This package supports a transparent feasibility/mathematical technical report.

## Decision and stopping boundary

A large Stage 4B on this benchmark would almost never activate the proposed mechanism. **Do not run it.** The [conditional protocol](STAGE4B_CONDITIONAL_PROTOCOL.md) defines historical, uniform, fixed-verified, dynamic-verified and SGD controls, shared establishment, thresholds, timing, resource ceilings, fresh-environment planning, endpoints and failure gates. It remains a proposal awaiting approval, with the present feasibility gate failed.

If you wish to continue later, first authorize a narrowly scoped **design-only** review of whether an independently motivated reusable-capability task and observable version contract can supply genuine opportunities under the fixed budget. It must preserve this negative result and cannot choose a benchmark for a favorable algorithm ranking. Active backup development/migration is a separate mechanism with consolidation prior art and explicit costs; it has not been authorized or attempted. No new router, copying, distillation, sweep, reset or world-model/control work began.

Stage 4A is finished. Stage 4B and all new mechanism work remain stopped pending your approval. See the [completion checklist](README.md) and [reproduction instructions](REPRODUCE.md).
''')
    print('Rendered report and three detailed evidence documents from verified tables.')


if __name__=='__main__':
    with budget('render_findings',60):main()
