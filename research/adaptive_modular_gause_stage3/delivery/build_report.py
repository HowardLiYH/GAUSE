"""Assemble documentation from verified saved tables; no scientific computation."""
import csv
import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parents[1]
BASE=HERE/'results'
def read(name):return json.loads((BASE/name).read_text())
def rows(name):return list(csv.DictReader((BASE/name).open()))
def table(head,body):
    return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|']+
                     ['| '+' | '.join(map(str,r))+' |' for r in body])+'\n'
def f(v):return f'{float(v):.5f}'
def pct(v):return f'{100*float(v):+.2f}%'
LABELS={'gated_continuous':'Gated continuous','gated_persistent':'Gated persistent',
    'competence_continuous':'Competence continuous','competence_persistent':'Competence persistent','matching':'Matching'}


def main():
    summary=read('analysis/summary.json');agg=summary['aggregates'];comps=summary['comparisons']
    assert not summary['strong_benefits']
    lookup={(r['condition'],r['system'],r['rule']):r for r in agg}
    absolute=table(['Policy','Update','Unchanged primary MSE','Changed primary MSE','B/C/D acquisition MSE'],[
        [LABELS[s],u.upper(),f(lookup['unchanged',s,u]['mse_primary']),f(lookup['changed',s,u]['mse_primary']),
         f(lookup['unchanged',s,u]['mse_acquisition'])] for s in LABELS for u in ['sgd','agem']])
    guards=rows('analysis/retention_guards.csv')
    tests=table(['Condition','Update','Contrast','Paired effect','95% CI (unadjusted)','Holm p','Improve / 12','Failed guards / 72'],[
        [r['condition'],r['rule'],r['contrast'],pct(r['mean']),f"[{pct(r['ci_low'])}, {pct(r['ci_high'])}]",f"{r['p_holm']:.3f}",
         r['benefiting_environments'],sum(g['condition']==r['condition'] and g['comparison']==r['comparison'] and g['passed']=='False' for g in guards)] for r in comps])
    interactions=table(['Condition','Allocation family','Absolute interaction','95% CI (unadjusted)','Holm p'],[
        [r['condition'],r['family'],f(r['mean']),f"[{f(r['ci_low'])}, {f(r['ci_high'])}]",f"{r['p_holm']:.3f}"] for r in summary['interactions']])
    stability=table(['Condition','Policy','Update','Within-visit switches','Mean duration','Gate violations (%)','Same-state disagreement (%)'],[
        [r['condition'],LABELS[r['system']],r['rule'],f"{r['within_visit_switches']:.2f}",f"{r['mean_assignment_duration']:.2f}",
         f"{100*r['gate_violation_rate']:.3f}",f"{100*r['continuous_disagreement_rate']:.3f}"] for r in agg])
    retention=table(['Condition','Policy','Update','A after B served / best','Unchanged return served / best','Dormant after A served / best'],[
        [r['condition'],LABELS[r['system']],r['rule']]+[f(r[k])+' / '+f(r[k+'_best']) for k in ['A_after_B','zero_shot_unchanged','dormant_after_A']] for r in agg])
    recovery=table(['Policy','Update','Changed-A online MSE','Other unchanged returns MSE'],[
        [LABELS[r['system']],r['rule'],f(r['mse_changed_A']),f(r['mse_unchanged_returns'])] for r in agg if r['condition']=='changed'])
    cost=rows('analysis/resources.csv');cost_table=[]
    for s in LABELS:
        for u in ['sgd','agem']:
            rr=[r for r in cost if r['system']==s and r['rule']==u]
            avg=lambda k:mean(float(r[k]) for r in rr)
            cost_table.append([LABELS[s],u,int(avg('native_assignment_calls')),int(avg('diagnostic_assignment_calls')),
                f"{avg('learning_forward_learner_examples'):.1f}",f"{avg('learning_backward_examples'):.1f}",
                f"{avg('observer_forward_learner_examples'):.1f}",f"{avg('observer_gradient_examples'):.1f}",f"{avg('amortized_simulation_cpu_seconds'):.3f}"])
    resource_table=table(['Policy','Update','Native choices','Observer choices','Native forward examples','Native gradient examples','Observer forward examples','Observer gradient examples','CPU s'],cost_table)
    ledger=read('budget_ledger.json')['attempts'];charges={}
    for a in ledger:charges[a['phase']]=charges.get(a['phase'],0)+a.get('measured_cpu_seconds',a['reserved_cpu_seconds'])
    budget=table(['Work','Charged CPU seconds'],[[k,f'{v:.6f}'] for k,v in charges.items()]+[['Total',f'{sum(charges.values()):.6f}']])
    offline=read('offline_stage2/summary.json')
    replay=rows('offline_stage2/replay_geometry.csv');replay_table=[]
    for s in ['original','gated','matching','monolith']:
        rr=[r for r in replay if r['system']==s]
        replay_table.append([s]+[f(mean(float(r[k]) for r in rr)) for k in ['mean_current_sacrifice','corr_sacrifice_current_gradient_squared','corr_sacrifice_gradient_dot']])
    replay_table=table(['Stage 2 system','Mean current-loss sacrifice','Mean correlation with current gradient²','Mean correlation with current/history dot'],replay_table)
    divergent=[r for r in rows('offline_stage2/paired_retention.csv') if r['improved_capability_worse_serving']=='True']
    divergent_table=table(['Condition','Environment','System','Update','Endpoint','Served change','Best change'],[
        [r[k] for k in ['condition','environment','system','rule','endpoint']]+[f(r['served_change']),f(r['capability_change'])] for r in divergent])
    phase=rows('offline_stage2/agem_phase_environment_effects.csv');phase_table=[]
    for c,p in [('unchanged','1'),('unchanged','2'),('changed','1'),('changed','2'),('changed','3')]:
        rr=[r for r in phase if r['condition']==c and r['phase']==p]
        phase_table.append([c,{'1':'B/C/D acquisition','2':'Unchanged returns','3':'Changed-A learning'}[p],
            f(mean(float(r['served_damage']) for r in rr)),f(mean(float(r['capability_damage']) for r in rr)),
            f(mean(float(r['capability_transfer']) for r in rr)),str(sum(float(r['served_damage'])<0 for r in rr))+'/'+str(len(rr))])
    phase_table=table(['Condition','Phase','Served damage change','Capability damage change','Positive transfer change','Lower served damage pairs'],phase_table)
    lock=json.loads((HERE/'configs/protocol_lock.json').read_text())
    report=f'''# Stage 3 report — stable learning allocation

**Completed research study, 30 November 2026.** Ten-update persistence markedly reduced recipient switching, but did not establish a reliable overall improvement. None of the 16 primary contrasts met the full prediction/retention criterion, and none of the four persistence-by-A-GEM interactions survived its separate multiplicity correction. Persistent gated GAUSE did not establish an advantage over persistent competence-only or matching. **Retain adaptive balanced matching as the working foundation; stop before Stage 4.** This decision does not assert universal matching superiority, equivalence of the policies, or failure of all possible stability mechanisms.

The package contains 480 reporting trajectories, 12 independent environments, two initializations, both return conditions, and ten configurations; 121 tests passed. All 5,614 prior tracked artifacts are preserved, with the previous root README archived exactly. The original GAUSE investigation remains closed. This is a separately authorized mechanism study, not a GAUSE v5 release or a validated superior algorithm.

Read the [directive](USER_STAGE3_DIRECTIVE.md), [design review](DESIGN_REVIEW.md), [mathematics](MATHEMATICS.md), [locked protocol](PROTOCOL.md), [progress checklist](README.md), and [reproduction guide](REPRODUCE.md). The [Stage 2 report](../adaptive_modular_gause/REPORT.md) and [historical final reassessment](../final_reassessment/REPORT.md) retain their original scope.

## Question and intervention

If a learner is repeatedly interrupted, allowing it a short uninterrupted period might improve skill development. We tested that idea by changing **when allocation decisions take effect**, while preserving the allocation scores and Stage 2 learning kernel. Persistent policies select immediately when the observed task changes, then every ten updates in that visit. Between selections, the same learner identity receives the updates. No future visit boundary or drift flag enters this decision.

The five policies are continuous/persistent quality-gated GAUSE, continuous/persistent competence-only, and the exact adaptive balanced matching baseline. SGD and A-GEM are crossed with all five. In figures, G-cont/G-hold denote the two gated policies; C-cont/C-hold denote competence-only. Matching retains its balanced map and switching penalty. Affinity updates use the actual committed learner, and the causal EMA server still predicts before the current target. The quality gate is a **selection-time property**; it need not hold during a commitment.

The two width-16 learners have 448 total parameters. Every conceptual trajectory commits 900 updates with 16 current examples per update and at most 128 stored historical examples. The task sequence is ABCDABCDA, 100 updates per visit. A shared, forced first A acquisition provides identical initial learning state before the ten arms branch. Thus the experiment estimates continuation effects conditional on that acquisition. Assignment persistence changes both continuity and response latency; it does not randomize an isolated number of switches.

## Design, locking and inference

Three previously inspected development environments provided one profile cell and six preflight cells (10 and 60 trajectories). Fresh reporting seeds were selected from 36001–36200 by accepting the first four in each pairing stratum, using metadata only. Selected seeds: 36001, 36002, 36003, 36004, 36005, 36006, 36008, 36009, 36011, 36012, 36013, 36017. Initializations: 8401 and 8402. The [seed audit](configs/seed_audit.json) records prior seed values and provenance. No reporting outcome selected an environment or interval.

Scientific source hash: `{lock['source_hash']}`. The [source lock](configs/source_lock.json), [protocol lock](configs/protocol_lock.json), and [reporting start record](results/reporting/start_lock.json) establish the sequence. This was a repository protocol lock, not external preregistration. The update kernel is the exact Stage 2 code object bound to an isolated allocation function; Stage 2 files/globals remain unchanged. Full-trajectory parity and held-interval checkpoint tests passed.

Primary loss is causal served MSE over rounds 100–899. Average two initializations within each environment; n=12, not 480. Report paired relative effects, two-sided t intervals with 11 degrees of freedom, and Holm p values across 16 primary tests. Interactions have a separate four-test family. Confidence intervals below are unadjusted. Inference remains conditional on this synthetic generator, balanced pairing design, two initialization seeds, observed task labels and one drift pattern.

Strong prediction benefit required all of: mean paired effect at most −10%; an interval entirely below zero; Holm p<.05; at least 8/12 improving environments; improvement in all three stratum means; and no environment-level violation of any of six protected endpoint tolerances. The tolerance is max(.01, 10% of the reference endpoint). No retention-led exception, interval sweep or post-hoc primary contrast was added.

## Absolute prediction and primary comparisons

Lower MSE is better. Acquisition is identical across the two return conditions, whose streams diverge later.

{absolute}

Primary contrasts: **A**, gated persistent versus gated continuous; **B**, competence persistent versus competence continuous; **C**, gated persistent versus competence persistent; **D**, gated persistent versus matching. Update rule and return condition are held fixed. Negative relative effects favor the first policy. These are averages of paired environment ratios, not ratios of the aggregate table above.

{tests}

No row passes the complete criterion. All rows violate at least one retention guard. For example, competence-only persistence with SGD improves unchanged-condition primary loss in 11/12 environments, with a mean −6.64% and an unadjusted interval below zero. It still falls short of the practical margin, does not survive Holm correction, and fails retention guards. This is descriptive evidence worth recording, not a validated stability gain.

Persistent gated GAUSE is descriptively worse than matching by +6.39%/+8.23% in the unchanged condition (SGD/A-GEM), and +9.52%/+1.94% after drift. Its mean advantage over persistent competence-only is −5.71%/−8.49% unchanged and −3.45%/−4.08% changed. None establishes the required affinity contribution. Matching has the lowest aggregate primary MSE within each condition/update comparison, but the study does not supply a universal ranking.

All 192 paired effects and all 1,152 retention guards are available, including unfavorable environments: [paired effects](results/analysis/paired_effects.csv), [guards](results/analysis/retention_guards.csv), [environment summaries](results/analysis/environment_summaries.csv), [full comparison table](results/analysis/comparisons.csv).

![Primary contrasts and unadjusted intervals](figures/02_primary_contrasts.png)

## Does stability interact with protection?

The interaction subtracts the SGD persistence effect from the A-GEM persistence effect in absolute MSE. Negative means a more favorable persistence effect under A-GEM; it does not mean superiority over matching.

{interactions}

Gated allocation after drift has a descriptively favorable interaction (−.01677), but its interval spans zero and Holm p=.524. There is no confirmed persistence-by-protection interaction. SGD and A-GEM therefore remain separately reported; Stage 3 does not retrospectively validate a universal choice of protection rule.

## Stability changed substantially; prediction did not improve reliably

The following are averages over environments after averaging initializations. Duration is the per-run mean length of uninterrupted same-task recipient runs, then averaged; it is not obtained by inverting an averaged switch count. Gate and disagreement percentages use the 800 continuation rounds. For competence/matching the gate column is a hypothetical diagnostic, not a property promised by those policies.

{stability}

For gated SGD, within-visit switching fell from 9.21 to .71 unchanged and from 32.83 to 1.63 after drift. Matching was already stable at .17 switches per run in either condition. Thus making gated allocation more stable did not remove matching's descriptive prediction advantage. Fewer switches alone are not a sufficient explanation or success criterion.

Persistent gated assignments violate the hypothetical current quality gate on about .52–.57% of unchanged rounds and 1.47–1.51% of changed rounds. On held rounds specifically, the same-state continuous choice disagrees about .94–1.00% and 2.63–2.77%, respectively. These infrequent disagreements can still affect later states; they are not alternative full continuous-policy trajectories. The raw traces include committed/max quality, shortfall, gate excess, score and quality changes since selection. Aggregate maxima are means of trajectory maxima, not a global bound.

The experiment records 43,200 ten-update probe windows, including the shared acquisition. `commitment_windows.csv` contains before/after served and best loss, first-recipient improvement, actual duration, switch flags and online MSE. `assignment_durations.csv` records realized durations, including intervals longer than ten when reassessment retains the same identity. `switch_start_associations.csv` summarizes whether a recipient change at the window start accompanies subsequent probe improvement, preserving environment, initialization and phase. These are descriptive groups: some start switches are revisit changes, and the decision to switch responds to learner state. They do not identify the causal effect of a switch or prove that a switch was unnecessary.

![Stability and commitment costs](figures/05_stability_and_commitment_cost.png)

## Retention, serving and changed-task recovery

Each entry below is served MSE / best whole-task expert MSE. The latter is a capability diagnostic, not a target-informed serving policy. A-after-B occurs before the two conditions diverge. All six endpoints enter the per-environment guards, so favorable averages cannot cancel a failed environment.

{retention}

For adaptation, aggregate changed-A online error and unchanged-return error answer different questions:

{recovery}

Persistence improves mean changed-A online error within both allocation families in this sample. It therefore does **not** support a simple claim that ten-step holds generally delayed changed-A recovery. Yet gated SGD loses overall because other unchanged returns deteriorate (.18170 to .21743), and matching still has lower mean changed-A error. Recovery curves at 0,1,5,20,50,100 updates are saved for every visit, with original-A and current-target capability distinguished. These checkpoint averages are diagnostics, not extra independent experiments.

The phase table also retains gradient conflict, projection frequency, energy and current progress. A-GEM's retained-energy summary is near one but does not imply no functional cost. SGD conflict is sampled by observers, while A-GEM can measure eligible native pairs more often; their conflict denominators differ. The raw validity masks and counts must be used rather than treating the two rates as equal-sample estimates. [Recovery data](results/analysis/recovery.csv) · [phase diagnostics](results/analysis/diagnostics_by_phase.csv) · [all aggregate metrics](results/analysis/aggregate_metrics.csv).

## Secondary Stage 2 analysis — existing data only

This section reads all 288 saved Stage 2 trajectories. It is separate from the fresh Stage 3 environments. No replay weight, serving rule, retention owner or model was trained or changed. The thresholds were specified in the Stage 3 protocol before this calculation.

**Replay geometry and sacrifice.** Every observed replay direction satisfied `||v||²=.25||g||²+.25||m||²+.5g·m`. Current-loss sacrifice is replay's post-update current loss minus the already recorded same-state unrestricted SGD shadow loss. The table averages within-run diagnostic summaries over the existing conditions/environments/initializations; correlations are descriptive, not pooled independent-observation inference.

{replay_table}

The population rows associate larger current gradients with larger sacrifice, consistent with a role for changed weighting. The monolith correlation differs. Memory direction, clipping, curvature and state also change, and there is no half-current-only randomized control. This exact energy identity cannot causally attribute nonlinear loss sacrifice to the .5 current-gradient coefficient. [All geometry rows](results/offline_stage2/replay_geometry.csv).

**Where A-GEM changes local interference.** Differences below are A-GEM minus SGD for sums over the fixed observed inactive-task probes. Initializations are averaged first. Each row averages 24 system/environment pairs from four Stage 2 systems and six environments; those pairs are dependent, not 24 new environments. The repeated acquisition rows are identical across conditions. Different phases have different numbers of observed steps; compare rules within a row, not the raw magnitudes across rows.

{phase_table}

Reduced local damage appears across acquisition, unchanged returns and changed-A learning, rather than exclusively in one phase. Positive transfer is also reduced. These local measurements do not guarantee better final retention: final capability and retrieval depend on the whole trajectory. [All phase/environment pairs with denominators](results/offline_stage2/agem_phase_environment_effects.csv).

**Capability can improve while serving worsens.** Three of 288 protected-versus-SGD environment/endpoint comparisons have this pattern; all three involve A-GEM. The table lists every flagged case, not only an illustrative example.

{divergent_table}

**Similar errors usually did not mean redundant competence.** Among {offline['observed_inactive_capability_records']:,} acquired inactive-task checkpoint records at t>=400, only {offline['apparent_redundancy_records']} have an expert-error gap at most 5% of zero-predictor MSE. Of those 143 records, both experts meet the 25%, 50%, and 75% zero-predictor-error thresholds in 1.40%, 7.69%, and 22.38% of cases, respectively. These are prespecified operational thresholds, not universal skill certificates. Similar losses often describe two insufficiently competent experts.

**Historical ownership is usually, but not always, the best expert.** The stored historical protection owner has the minimum task-average probe error in {100*offline['pooled_owner_best_fraction']:.2f}% of those checkpoint records. The remaining cases show why ownership cannot be equated with verified retention responsibility. This pooled percentage counts correlated task/checkpoint observations; it is not an independent success rate or a handover guarantee. [Full ownership rows](results/offline_stage2/capability_ownership.csv) and [environment-level summaries and denominators](results/offline_stage2/ownership_by_environment.csv) preserve the heterogeneity. Responsibility transfer remains unimplemented.

## Resources and execution record

All configurations have 448 trainable parameters (3,584 numeric bytes), at most 128 stored examples, 14,368 allocated FIFO numeric bytes, and 19,000 recorded persistent-state numeric bytes including instrumentation. Python object/process overhead is separate. Native current gradients use 14,400 examples per conceptual trajectory; A-GEM adds historical gradients only where eligible. The table averages across the two conditions and all reporting runs. CPU includes observers/checkpoint storage, with the shared prefix amortized across ten arms; it is not deployment-only latency. Forward/gradient counts are learner-example work counters, not calibrated hardware FLOPs.

{resource_table}

Persistence reduces native assignment decisions from 800 to 80, with the other 720 same-state choices counted as diagnostic work. The 100 forced prefix choices are also diagnostic. **It does not save 90% of model forwards**: all expert predictions remain needed for the inherited EMA feedback. Matching's assignment search and a two-way competence choice are not equal-cost operations simply because each is one decision. Timing and work counters are both supplied. Each run also records temporary-array bounds, trace/tape storage, and worker process peak RSS; RSS is a process-lifetime high-water mark, not isolated per-arm native memory.

Reporting used 48 cells, 432,000 conceptual and 388,800 unique computed commits, taking 380.891865 measured worker CPU-seconds. No reporting cell failed. At most two workers with one numerical thread each were used on the local CPU. The full charged ledger below includes development, tests, verification, analyses, the failed plot attempt, its repair, and a conservative 60-second allowance for small interactive delivery inspections outside individually timed jobs. Unused reservations for completed timed work are replaced by measured CPU; the conservative delivery allowance is retained in full.

{budget}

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
'''
    (HERE/'REPORT.md').write_text(report)
    print(f'Wrote REPORT.md: {len(report):,} characters; charged CPU {sum(charges.values()):.6f}s')


if __name__=='__main__':main()
