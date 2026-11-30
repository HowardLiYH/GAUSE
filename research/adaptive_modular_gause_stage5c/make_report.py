"""Post-analysis presentation only; all primary results come from locked analysis."""
import csv,gzip,json
from collections import defaultdict,Counter
import numpy as np
from .common import ROOT

def readcsv(name):
    with gzip.open(ROOT/'analysis'/name,'rt') as f:return list(csv.DictReader(f))
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'
def main():
    cc=json.loads((ROOT/'analysis/comparisons.json').read_text());means=json.loads((ROOT/'analysis/group_means.json').read_text())
    primary=[r for r in cc if r['comparison_family']=='primary'];secondary=[r for r in cc if r['comparison_family']=='secondary']
    group={(r['family'],r['condition'],r['rule'],r['policy']):r for r in means}
    lines=['# Stage 5C: Flexible learning allocation — final report','',
      '**Decision: retain balanced matching as the working reference; preserve nonempty matching as a promising experimental comparator, not a validated retention-safe replacement. Close this feasible-set study.**',
      '',
      'Relaxing equal task counts produced a substantial, consistent prediction benefit in the versioned calibration context. Nonempty matching reduced paired prediction loss by **14.63% with SGD and 19.49% with A-GEM**, improving **12/12 environments** under each rule. However, its retention guards failed in **10/12 and 8/12 environments**, chiefly for A1 before its recurrence. Unrestricted matching also improved calibration prediction but had more concentration and retention failures. The original balanced benchmark showed no reliable prediction benefit. **None of the twelve primary contrasts passed the joint prediction, consistency and retention criterion.**',
      '',
      'This is evidence that equal task counts can be a harmful architectural constraint in a tested context, together with evidence that removing that constraint does not solve retained knowledge. It is neither a null result about every outcome nor a validated superior continual-learning algorithm.',
      '',
      '## Design and implementation',
      '',
      'The [directive](USER_STAGE5C_DIRECTIVE.md), [critical design review](DESIGN_REVIEW.md), [mathematics](MATHEMATICS.md), [protocol](PROTOCOL.md) and [configuration](configs/protocol.json) define the study. Only the feasible map set changed: 6 balanced maps, 14 nonempty maps, or all 16 maps. Costs, EMA, initial acquisition, switching penalties, deterministic tie rules, serving, gradients, protection and each benchmark’s observation/memory contract remained fixed. Two width-16 tanh experts contain 448 parameters. All six arms received exactly one committed update per round.',
      '',
      'Original: 12 fresh environments, four per true hidden pairing stratum; two initializations; unchanged and changed A; 900 steps; learning rate .1, switch cost .03, EMA .2; 128 replay examples. Calibration: 12 independent fresh environments without invented strata; two initializations; 1,200 steps; learning rate .03, switch cost .1, EMA .2; five versioned capability records within 14,336 packed evidence/metadata bytes. Latest observed A-version EMA supplies the A-parent ownership cost. A0 is retained after A1. The inherited initial 100-step A acquisition is common to every policy and rule.',
      '',
      'All **432 reporting trajectories / 432,000 committed updates** were completed, with no failed or discarded reporting run, no tuning, and no changed decision thresholds. [Seed provenance](configs/seed_audit.json) was selected without performance inspection. [Source locks](configs/source_lock.json) precede the [reporting start](results/reporting_start.json); these are local locks, not external preregistration. Prior artifacts and implementations remain unchanged; the [previous README](archive/README-at-5aa2a58.md) is archived exactly.',
      '',
      'The two families are separate contexts. Differences in rates, feedback, memory, schedules and generators prevent attributing the difference between families solely to task structure. This remains synthetic supervised mechanism research, not real-data, label-free, world-model or closed-loop control validation.',
      '',
      '## Prediction and the joint decision',
      '',
      'Primary loss is causal served minibatch MSE after the common first 100 steps. Initializations are averaged within each environment before relative effects and inference. Negative effects favor the candidate. Intervals below are two-sided, unadjusted 95% t intervals with 11 degrees of freedom; Holm adjustment covers all twelve primary contrasts. Bonferroni simultaneous intervals, absolute paired differences, stratum means and every environment are in [comparisons](analysis/comparisons.json) and [paired environments](analysis/paired_environments.csv.gz). Relative effects average environment ratios and therefore need not equal the ratio of the absolute means.',
      '']
    lines.append(table(['Context','Rule','Candidate','Balanced MSE','Candidate MSE','Paired effect [95% CI]','Holm p','Improve /12','Retention failures /12'],[
       [f"{r['family']} {r['condition']}",r['rule'],r['candidate'],f"{r['reference_mse']:.5f}",f"{r['candidate_mse']:.5f}",f"{100*r['mean']:+.2f}% [{100*r['lower']:+.2f}, {100*r['upper']:+.2f}]",f"{r['holm_p']:.3g}",r['improving_environments'],r['retention_failed_environments']] for r in primary]))
    lines+=['All four calibration comparisons pass the prediction margin (mean ≤−10%), uncertainty and environment consistency conditions. All fail retention. The eight original comparisons fail to establish a reliable practical prediction benefit; they also have retention failures. This does not prove equivalence or universal harm. No stratum requirement was applied to calibration.',
      '', '![Primary paired effects](figures/paired_effects.png)', '', '![Absolute prediction outcomes](figures/prediction.png)', '',
      'Secondary nonempty versus unrestricted comparisons use a separate six-comparison Holm family. These do not replace the primary gates:', '']
    lines.append(table(['Context','Rule','Nonempty vs unrestricted','95% CI','Secondary Holm p'],[[f"{r['family']} {r['condition']}",r['rule'],f"{100*r['mean']:+.2f}%",f"[{100*r['lower']:+.2f}, {100*r['upper']:+.2f}]",f"{r['holm_p']:.3g}"] for r in secondary]))
    lines+=['Calibration SGD favors nonempty over unrestricted by 2.58% (secondary Holm p≈.038), below the 10% practical margin. The A-GEM secondary difference is uncertain. Neither secondary contrast establishes a generally superior replacement.', '',
      '## What changed in allocation and actual learning', '',
      'In calibration, nonempty matching spends 97.56% (SGD) / 98.73% (A-GEM) of post-prefix rounds in the ABC/D parent grouping, an unequal assignment excluded by hard balance. A denotes the parent slot, including whichever A version was most recently observed. This measured correspondence supports the useful-grouping interpretation; it does not prove that this map is globally optimal or isolate grouping as a causal mediator.', '']
    rows=[]
    for r in means:
        rows.append([f"{r['family']} {r['condition']}",r['rule'],r['policy'],f"{100*r['ownership_2_2_fraction']:.1f}%",f"{100*(r['ownership_3_1_fraction']+r['ownership_1_3_fraction']):.1f}%",f"{100*(r['ownership_4_0_fraction']+r['ownership_0_4_fraction']):.1f}%",f"{100*r['expert0_update_fraction']:.1f}%",f"{100*r['expert0_serve_fraction']:.1f}%",f"{r['expert1_longest_no_update']:.0f}"])
    lines.append(table(['Context','Rule','Policy','2/2','Unequal nonempty','All to one','Expert 0 updates','Expert 0 serving','Mean longest expert 1 idle streak'],rows))
    lines+=['All frequencies are post-prefix; the idle-streak column counts actual rounds without a committed update. Exact labeled 3/1 versus 1/3 and 4/0 versus 0/4 fractions, episode durations, switches and protection composition are retained in [environment metrics](analysis/environment_metrics.csv) and [ownership episodes](analysis/ownership_episodes.csv.gz). The initial expert-0 acquisition anchors persistent identity; asymmetry is not evidence of intrinsic expert quality. Serving is selected before current targets, while owner maps are recorded after the current allocation decision.', '',
      'Unrestricted calibration spends 26.13% / 23.91% of rounds in 4/0 ownership. Expert 1 receives only 14.09% / 12.89% of post-prefix updates, compared with 19.87% / 19.07% under nonempty matching. Nevertheless unrestricted calibration still beats balanced matching on average prediction. Concentration is therefore not automatically failure. It is associated here with reduced backup training and extra retention problems, not proved to cause every loss.', '',
      'Nonempty ownership does not ensure balanced updates: only the active workload triggers a commit. Likewise, an idle expert remains present, scored and available to serve or regain ownership. Task counts, update counts and serving counts are different measurements; none estimates required neural parameter capacity.', '',
      '![Ownership counts](figures/ownership.png)', '', '![Training and serving utilization](figures/utilization.png)', '',
      '## Version-specific retention, acquisition and recovery', '',
      'Each original environment has six protected endpoints; each calibration environment has twenty, including separate A0/A1 recurrence and final-state checks. The candidate must stay within max(.01, 10% of the balanced endpoint) at **every** endpoint in **every** environment. [All 2,304 primary and secondary endpoint checks](analysis/retention_guards.csv.gz) remain available; no old version was declared obsolete.', '']
    guards=readcsv('retention_guards.csv.gz');rows=[]
    for rule in ('sgd','agem'):
        for policy in ('nonempty','unrestricted'):
            bad=[r for r in guards if r['family']=='calibration' and r['rule']==rule and r['candidate']==policy and r['reference']=='balanced' and r['passed']=='False']
            counts=Counter(r['endpoint'] for r in bad)
            rows.append([rule,policy,'; '.join(f'{k}: {n}/12' for k,n in counts.most_common())])
    lines.append(table(['Rule','Policy','Failed versioned endpoints (environment counts)'],rows))
    lines+=['The main nonempty failure is **A1 before its recurrence**: served and population-best guards both fail in 10/12 SGD and 8/12 A-GEM environments. Because the population-best loss also worsens, changing only prediction serving would not repair this endpoint. The pattern warrants attention to retention inside the experts; it does not by itself prove insufficient capacity or identify the correct protection mechanism.', '']
    rows=[]
    for rule in ('sgd','agem'):
        for p in ('balanced','nonempty','unrestricted'):
            r=group['calibration','versioned',rule,p]
            rows.append([rule,p,*[f'{r[k]:.4f}' for k in ('A0_before_return1','A0_before_return1_best','A0_before_return2','A0_before_return2_best','A1_before_return','A1_before_return_best','final_A0_best','final_A1_best','final_BCD_best')]])
    lines.append(table(['Rule','Policy','A0 return 1 served','A0 return 1 best','A0 return 2 served','A0 return 2 best','A1 return served','A1 return best','Final A0 best','Final A1 best','Final BCD best'],rows))
    lines+=['Final mean A1 loss alone would miss the earlier A1 recurrence failure. Means can also hide individual environment violations. The fixed checks therefore preserve intermediate old/new version performance separately.', '',
      'Acquisition coverage uses population-best loss ≤50% of a frozen zero-predictor reference. It is a descriptive threshold, not certified M4 adequacy. First-visit acquisition and ever-acquired coverage are separate. The following calibration counts average over 24 trajectories:', '']
    rows=[]
    for rule in ('sgd','agem'):
        for p in ('balanced','nonempty','unrestricted'):
            r=group['calibration','versioned',rule,p];rows.append([rule,p,*[f'{r[k]:.3f}' for k in ('first_visit_acquired_count','final_retained_first_count','ever_acquired_count','final_retained_ever_count')]])
    lines.append(table(['Rule','Policy','Acquired at first visit /5','Those retained finally','Ever acquired /5','Those retained finally'],rows))
    versions=readcsv('version_recovery.csv.gz');rows=[]
    for rule in ('sgd','agem'):
        for p in ('balanced','nonempty','unrestricted'):
            for cap in ('0','4'):
                rr=[r for r in versions if r['family']=='calibration' and r['rule']==rule and r['policy']==p and r['capability']==cap]
                first=[r for r in rr if r['recurrence']=='False'];ret=[r for r in rr if r['recurrence']=='True']
                avg=lambda ss,k:np.mean([float(r[k]) for r in ss])
                rows.append([rule,p,'A0' if cap=='0' else 'A1',f"{avg(first,'end_best'):.4f}",f"{avg(ret,'zero_shot_served'):.4f}",f"{avg(ret,'zero_shot_best'):.4f}",f"{avg(ret,'end_best'):.4f}",f"{avg(ret,'recurrence_forgetting'):.4f}"])
    lines.append(table(['Rule','Policy','Version','First acquisition best','Mean return served','Mean return best','Mean return end best','Return forgetting vs best earlier endpoint'],rows))
    lines+=['The A0 recurrence summary averages two returns for description only; the actual guards test them separately. Detailed recovery after 0/1/5/20/50/100 updates, individual B/C/D recurrences and all dormant task losses are in [probe curves](analysis/probe_curves.csv.gz), [version recovery](analysis/version_recovery.csv.gz) and [capability coverage](analysis/capability_coverage.csv.gz). B/C/D macro guards do not imply that every individual workload is unharmed.', '',
      '![A0 and A1 retention](figures/version_retention.png)', '',
      '## Undertrained experts, projection and concentration cases', '',
      'An expert is labeled previously undertrained only when it had fewer than 50 commits before the visit. This is a diagnostic, not an exploration rule. [All 8,640 expert/visit acquisition records](analysis/expert_acquisition.csv.gz) show prior commits, new commits, start/end active-task loss and progress. Every no-update expert retained exactly the same fixed-probe loss over that visit. The following calibration summaries pool these descriptive records; they are not independent statistical samples:', '']
    ac=readcsv('expert_acquisition.csv.gz');rows=[]
    for rule in ('sgd','agem'):
        for p in ('balanced','nonempty','unrestricted'):
            rr=[r for r in ac if r['family']=='calibration' and r['rule']==rule and r['policy']==p and r['previously_undertrained']=='True']
            rows.append([rule,p,len(rr),sum(int(r['commits_in_visit'])==0 for r in rr),f"{np.mean([int(r['commits_in_visit']) for r in rr]):.1f}",f"{np.mean([float(r['progress']) for r in rr]):.4f}"])
    lines.append(table(['Rule','Policy','Undertrained expert-visits','Received no updates','Mean updates','Mean active-task progress'],rows))
    rows=[]
    for r in means:
        if r['rule']=='agem':rows.append([f"{r['family']} {r['condition']}",r['policy'],f"{100*r['projection_fraction']:.2f}%",f"{r['mean_retained_gradient_energy']:.4f}",f"{r['expert0_mean_protected_members']:.2f}",f"{r['expert1_mean_protected_members']:.2f}"])
    lines.append(table(['A-GEM context','Policy','Projection fraction','Raw gradient energy retained','Expert 0 protected members','Expert 1 protected members'],rows))
    lines+=['A-GEM protects sampled history in the recorded recipient. An aggregate first-order constraint is not a guarantee for every capability or a finite learning trajectory. In calibration, nonempty matching projects less often and retains more gradient energy while still failing A1 retention. This observation does not establish whether sampling, conflicting constraints, finite updates or representation sharing is the causal bottleneck.', '']
    cases=json.loads((ROOT/'analysis/concentration_cases.json').read_text());rows=[]
    for c in cases:
        b=next(r for r in c['policy_diagnostics'] if r['policy']=='balanced');u=next(r for r in c['policy_diagnostics'] if r['policy']=='unrestricted')
        rows.append([f"{c['family']} {c['condition']}",c['rule'],c['environment'],f"{100*c['relative_effect']:+.2f}%",f"{100*(u['ownership_4_0_fraction']+u['ownership_0_4_fraction']):.1f}%",f"{100*u['expert1_update_fraction']:.1f}%",f"{b['final_retained_ever_count']:.1f} → {u['final_retained_ever_count']:.1f}"])
    lines.append(table(['Context','Rule','Environment','Unrestricted prediction effect','All-to-one rounds','Expert 1 updates','Final retained coverage balanced → unrestricted'],rows))
    lines+=['These cases were selected descriptively as the largest unrestricted relative prediction harm (or smallest gain if all improve) within each context/rule. They are not an additional hypothesis test or proof that concentration caused the outcome. Calibration still improves prediction in these cases; its harms concern protected endpoints and coverage. No counterfactual exploration or capacity intervention was run.', '',
      '## Verification, resources and interpretation boundary', '',
      '**14 tests passed.** Six complete balanced trajectories matched preserved implementations exactly. All 18 preflight checkpoints and twelve reporting checkpoints continued exactly. [Final verification](verification/final_checks.json) independently reconstructs the 18 paired contrasts and all guard arithmetic, checks 17,280 packed version states and preserves all 7,437 prior files. [Additional verification](verification/extra_checks.json) compares full acquisition states in 72 groups and recomputes 1,440 environment-level versioned endpoints directly from raw boundaries. The additional audit was written after the prospective source lock; it changes no estimator, outcome or decision criterion.', '',
      'The study used CPU only, one worker and one numerical thread. [Resource accounting](RESOURCES.md) includes preflight, references, tests, reporting, analysis, verification and routine-work allowance. [Reproduction instructions](REPRODUCE.md) describe exact sources, seeds, checkpoints and outputs. Equal commits and permitted observations do not imply equal floating-point work: 14/16-map enumeration costs more than six maps, and A-GEM history reads depend on the trajectory. Saved evaluation artifacts are not hidden learner memory.', '',
      'The positive evidence supports investigating the relationship between allocation and retained knowledge. It does not validate flexible matching as a novel algorithm, establish capacity-aware allocation, show that equal specialization is universally necessary, or justify a GAUSE v5 release. Original GAUSE closure and Stage 5A/5A.1 estimator conclusions remain intact.', '',
      '## Final recommendation and stop', '',
      'Keep balanced matching as the working reference because no relaxed policy passes the agreed joint criterion. Preserve the strong calibration prediction benefit of nonempty matching and its measured ABC/D grouping; do not discard this positive result merely because the retention gate failed. Keep nonempty matching as a future experimental comparator, with its limitations visible.', '',
      'Of the two proposed future priorities, **selective knowledge protection deserves the next design review before fixed-capacity compositional architecture**. The strongest new signal is useful unequal allocation accompanied by a specific population-best version-retention failure. This points more directly to a protection question than to another M2/M4 sweep. It does not establish that a new protection rule will succeed. A credible future design would need to specify which capability is being preserved, how evidence identifies interference, what update/parameter directions are constrained, and how it maintains the same memory/update budget without silently retiring A0 or A1.', '',
      'Fixed-capacity compositional experts remain a substantive alternative because whole-expert parent ownership cannot express all shared and version-specific components. These results do not demonstrate that compositional structure is required, nor measure the capacity of a shared representation. Capacity-aware work would need operational estimates of available parameter directions, protected directions, sharing, interference, workload demand and future learning requirements; simple task counts supply none of these.', '',
      '**Stage 5C is concluded.** No additional experiment, soft-balancing sweep, estimator change, new protection mechanism, transfer, compositional implementation, expansion, plasticity renewal or world-model/control work is started. See the [standalone recommendation](RECOMMENDATION.md) and [completion checklist](README.md).']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('Wrote REPORT.md from the locked analysis outputs.')
if __name__=='__main__':main()
