"""Presentation of completed, locked analysis; no outcome definitions or training."""
import csv
import gzip
import json
import sys
from collections import defaultdict
import numpy as np
from scipy.stats import t as student
from .common import ROOT

LABELS={'nonempty_gem_vs_nonempty_agem':'Nonempty GEM / nonempty A-GEM',
    'balanced_gem_vs_balanced_agem':'Balanced GEM / balanced A-GEM',
    'nonempty_gem_vs_balanced_gem':'Nonempty GEM / balanced GEM',
    'nonempty_gem_vs_balanced_agem':'Nonempty GEM / balanced A-GEM'}


def read_csv(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt') as f:return list(csv.DictReader(f))


def verdict(value):return 'PASS' if value else 'FAIL'


def render_figures(env,tests,comparisons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})
    fig,axes=plt.subplots(1,2,figsize=(13,5.3),gridspec_kw={'width_ratios':[1.3,1]})
    for j,c in enumerate(comparisons):
        t=next(t for t in tests if t['comparison']==c['comparison'] and t['kind']=='reduction' and t['endpoint']=='mse_primary')
        color='#2171b5' if c['joint_prediction_retention_success'] else '#a94442'
        axes[0].errorbar(100*t['mean'],j,xerr=[[100*(t['mean']-t['lower'])],[100*(t['upper']-t['mean'])]],fmt='o',color=color,capsize=4)
    axes[0].set_yticks(range(4),[LABELS[c['comparison']] for c in comparisons]);axes[0].invert_yaxis()
    axes[0].axvline(0,color='0.4',lw=1);axes[0].axvline(-10,color='0.4',ls=':',lw=1)
    axes[0].set_xlabel('Paired prediction effect (%) — lower is better')
    axes[0].set_title('Causal prediction: environment mean and 95% CI\nDotted line: −10% practical target')
    arms=[(p,r) for p in ('balanced','nonempty') for r in ('sgd','agem','gem')]
    for j,(p,r) in enumerate(arms):
        values=np.array([float(x['A1_before_return_best']) for x in env if x['policy']==p and x['rule']==r])
        center=values.mean();half=student.ppf(.975,11)*values.std(ddof=1)/np.sqrt(12)
        axes[1].errorbar(j,center,yerr=half,fmt='o',color='#2171b5' if p=='balanced' else '#d17b16',capsize=4)
        axes[1].scatter(j+np.linspace(-.12,.12,12),values,s=12,alpha=.35,color='0.35')
    axes[1].set_xticks(range(6),[f'{p}\n{r.upper()}' for p,r in arms],rotation=35,ha='right')
    axes[1].set_ylabel('A1 population-best probe MSE before recurrence')
    axes[1].set_title('Retained A1: all 12 environments\nMeans and descriptive 95% intervals')
    fig.suptitle('Stage 6B — 144 fresh trajectories; no further protection sweep',fontsize=12)
    fig.tight_layout();fig.savefig(ROOT/'figures/prediction_and_retention.png');plt.close(fig)


def main():
    out=ROOT/'analysis';tests=json.loads((out/'tests.json').read_text());comps=json.loads((out/'comparisons.json').read_text())
    means=json.loads((out/'group_means.json').read_text());summary=json.loads((out/'analysis_summary.json').read_text())
    env=read_csv(out/'environment_metrics.csv');guards=read_csv(out/'retention_guards.csv.gz')
    pmeans=json.loads((out/'protection_means.json').read_text());gmeans=json.loads((out/'geometry_means.json').read_text())
    finite={(r['policy'],r['rule'],r['quantity']):r['mean'] for r in json.loads((out/'exploratory_finite_magnitudes.json').read_text())['rows']}
    penvs=read_csv(out/'protection_environments.csv.gz')
    repair=comps[0]['retention_led_protection_repair'];joint=summary['central_nonempty_repair_and_advantage']
    headline=('The central nonempty protection-repair and prediction-advantage criterion passed in this benchmark.' if joint else
        'The direct nonempty protection-repair criterion passed, but the combined advantage over the working reference did not.' if repair else
        'The approved nonempty protection-repair criterion did not pass.')
    text=['# Stage 6B: final standalone gradient-protection experiment','',
        '**Complete — 30 November 2026.** '+headline+' All 144 approved reporting trajectories are included. Stage 6B is concluded; there will be no further standalone GEM/protection, replay-weight, EMA or affinity sweep. Stage 7A modular architecture is the next major milestone, independent of this outcome, and requires its separately approved experimental protocol.', '',
        'The study replaces only the selected expert’s aggregate A-GEM constraint with individual capability constraints. All original source implementations and results remain preserved. [Approved contract](PROTOCOL.md), [user approval](USER_APPROVAL.md), [source lock](configs/source_lock.json), [recommendation](RECOMMENDATION.md).', '',
        '## Design, parity and resource boundary', '',
        'Twelve fresh environments × two initializations × balanced/nonempty allocation × SGD/A-GEM/GEM = **144 trajectories**, each with 1200 updates. The environment, schedule, EMA .2, historical-recipient protection, versioned replay, learning rate .03, switch penalty .1, norm-10 clipping, 448 parameters and 14,336-byte evidence allocation are unchanged. The sampler uses the same rule and time-indexed random tapes; GEM receives no additional examples. Exact sample IDs match at identical states, but eligibility and IDs can differ after trajectories diverge.', '',
        'Four full SGD/A-GEM preflight arms match preserved Stage 5C traces, checkpoints, assessments and boundaries exactly. All six arms share an exact first 100-update prefix. Fourteen tests and independent numerical-solver checks passed. Preflight and tests used only the previously observed development environment/initialization, apart from pure vector/statistical fixtures. A conservative approximately 2011-CPU-second full-run projection passed the 7200-second gate before fresh reporting. [Preflight](verification/preflight.json), [verification](verification/final_checks.json), [resources](RESOURCES.md).', '',
        'Two implementation-check issues were corrected before reporting: scalar checkpoint values needed restoration as zero-dimensional mutable arrays, and exactly constant inference vectors needed explicit zero-variance handling to avoid floating-point residual variance. The failed test log, original helper/test versions and CPU charge remain archived. No reporting outcome informed those corrections. No locked scientific source or protocol changed during reporting.', '',
        'Initializations are averaged within each environment before relative effects are computed. Twelve environments are the inference units. The approved combined family contains four prediction-reduction tests, four direct A1 served/best reduction tests, and two prediction-noninferiority tests. Holm correction covers all ten. All twenty retention endpoints must pass in every environment, with tolerance max(.01, .1 × reference loss). A smaller sampled-gradient violation is not a success criterion.', '',
        '## Absolute outcomes for every arm', '',
        'These are means of environment means. A1 acquisition is measured at the end of its first visit; A1 retained loss is immediately before its first recurrence. The causal server and the best expert under independent evaluation are reported separately.', '',
        '| Allocation / update | Causal prediction MSE | A1 acquisition, best | A1 before return, served | A1 before return, best | A1 dormant forgetting, best |',
        '|---|---:|---:|---:|---:|---:|']
    for r in means:
        text.append(f"| {r['policy']} / {r['rule'].upper()} | {r['mse_primary']:.6f} | {r['A1_first_acquisition_best']:.6f} | {r['A1_before_return']:.6f} | {r['A1_before_return_best']:.6f} | {r['A1_dormant_forgetting_best']:+.6f} |")
    text += ['', 'SGD supplies descriptive controls. Its contrasts are not substituted for the approved primary family. Full environment values, recovery curves, individual B/C/D losses, A0/A1 guards, acquisition and coverage remain in the [analysis directory](analysis).', '',
        'Smaller acquisition-to-return forgetting is not sufficient evidence of better retained competence. Nonempty GEM acquires A1 less well than nonempty A-GEM before reaching a similar pre-recurrence loss, so part of its smaller forgetting increment reflects a worse starting point. The absolute acquisition and retained losses above must be read together.', '',
        '## Four principal prediction comparisons', '',
        'Negative relative effects favor the candidate. Intervals below are ordinary environment-level 95% intervals; decisions also require Holm p<.05, at least 10% improvement, at least 8/12 improving environments, and every retention guard.', '',
        '| Candidate / reference | Relative prediction effect [95% CI] | Holm p | Improving environments | Environments failing any retention guard | Joint prediction/retention result |',
        '|---|---:|---:|---:|---:|---|']
    for c in comps:
        t=next(t for t in tests if t['comparison']==c['comparison'] and t['kind']=='reduction' and t['endpoint']=='mse_primary')
        text.append(f"| {LABELS[c['comparison']]} | {100*t['mean']:+.2f}% [{100*t['lower']:+.2f}, {100*t['upper']:+.2f}] | {t['holm_p']:.5g} | {t['improving_environments']}/12 | {c['retention_failed_environments']}/12 | {verdict(c['joint_prediction_retention_success'])} |")
    text += ['', '## Prospective retention-led decision', '',
        'A protection repair requires both A1 served and best losses to improve by at least 10%, each with favorable 95% interval, Holm p<.05 and at least 8/12 favorable environments. Prediction must be noninferior within the approved 5% margin, and all twenty guards must pass. This criterion is prospective; it does not reclassify Stage 5C or Stage 6A.', '',
        '| Direct comparison | A1 served reduction gate | A1 best reduction gate | Prediction 5% noninferiority gate | All retention guards | Protection repair |',
        '|---|---|---|---|---|---|']
    for c in comps[:2]:
        ts=[t for t in tests if t['comparison']==c['comparison']]
        served=next(t for t in ts if t['endpoint']=='A1_before_return');best=next(t for t in ts if t['endpoint']=='A1_before_return_best');ni=next(t for t in ts if t['kind']=='noninferiority')
        text.append(f"| {LABELS[c['comparison']]} | {verdict(served['benefit_pass'])} | {verdict(best['benefit_pass'])} | {verdict(ni['noninferiority_pass'])} | {verdict(c['all_retention_guards_pass'])} | {verdict(c['retention_led_protection_repair'])} |")
    text += ['', '### Complete ten-test family', '',
        'Reduction rows report relative mean effects and ordinary two-sided 95% intervals. Noninferiority rows report the same mean effect with an ordinary one-sided 95% upper bound; the approved margin is +5%. Simultaneous Bonferroni 99.5% intervals/bounds and raw p-values are preserved in [tests.json](analysis/tests.json); Holm, not those descriptive ordinary intervals alone, controls decisions.', '',
        '| Comparison | Endpoint / test | Mean effect | Ordinary interval or upper bound | Raw p | Holm p |', '|---|---|---:|---:|---:|---:|']
    for t in tests:
        interval=(f"upper {100*t['upper_one_sided']:+.2f}%" if t['kind']=='noninferiority' else f"[{100*t['lower']:+.2f}%, {100*t['upper']:+.2f}%]")
        text.append(f"| {LABELS[t['comparison']]} | {t['endpoint']} / {t['kind']} | {100*t['mean']:+.2f}% | {interval} | {t['p']:.5g} | {t['holm_p']:.5g} |")
    text += ['', '![Prediction and retained A1 outcomes](figures/prediction_and_retention.png)', '',
        'Red prediction markers indicate failure of the complete joint criterion, including retention; a negative prediction effect can still be a real prediction benefit. The right panel uses blue for balanced allocation and orange for nonempty allocation.', '',
        '## Protection geometry versus retained knowledge', '',
        'The observer measures the actual update ending every tenth round, independently of learning. It covers all previously observed inactive capabilities. Rates are computed within each run’s stated condition, averaged over initializations and then environments; checkpoints are not independent replications. A-GEM and GEM rows now describe their own learned trajectories, not an identical-state counterfactual. SGD’s replay gradients are hypothetical observer quantities; SGD itself reads no history.', '',
        'The focal table conditions on A1 being sampled during its dormant interval. Sample-compatible probe conflict measures disagreement on independent evaluation gradients. Sample-compatible finite probe damage includes mismatch and finite-step effects; these mechanisms overlap.', '',
        '| Source arm | Sampled A1 conflict after update direction | Probe conflict on sampled A1 | Probe conflict despite sampled compatibility | Finite probe damage despite sampled compatibility |',
        '|---|---:|---:|---:|---:|']
    keys=['individual_conflict_after','probe_conflict_sampled','sample_compatible_probe_conflict','sample_compatible_probe_damage']
    for p in ('balanced','nonempty'):
        for rule in ('sgd','agem','gem'):
            r=next(x for x in pmeans if x['policy']==p and x['rule']==rule and x['phase']=='A1_dormant' and x['capability']==4)
            text.append('| '+p+' / '+rule.upper()+' | '+' | '.join('unavailable' if r[k] is None else f'{100*r[k]:.2f}%' for k in keys)+' |')
    text += ['', 'The sample-compatible subsets differ: GEM makes all sampled directions compatible, while the A-GEM subset excludes its violating directions. An increase in a conditional damage rate is therefore not a matched-state causal effect. Overall sampled-state probe-conflict rates provide a clearer descriptive comparison, and the retained-loss endpoints decide the actual repair claim.', '',
        'Actual selected-expert damage is distinct from population-best damage. First-order compatibility is distinct from finite-step retention. Solver feasibility and descent diagnostics cannot override the endpoint and guard results. All capability/phase rows, conditioning counts, energy retained, zero directions, replay counts and positive backward transfer are in the [diagnostic appendix](DIAGNOSTICS.md).', '',
        'A post-primary-analysis magnitude disclosure uses only the already-recorded finite-step loss differences. It adds no new gradients, training or success tests. Small positive changes can produce high damage frequencies when constraints place a direction on a first-order boundary; frequency should be read alongside magnitude. [Exploratory finite-step magnitudes](analysis/exploratory_finite_magnitudes.json).', '',
        f"For sampled dormant A1 observations, nonempty A-GEM's mean positive finite-step replay-loss change is {finite['nonempty','agem','mean_positive_sampled_finite_change']:.6f}, versus {finite['nonempty','gem','mean_positive_sampled_finite_change']:.6f} for nonempty GEM. Mean signed replay-loss changes are {finite['nonempty','agem','mean_sampled_finite_change']:+.6f} and {finite['nonempty','gem','mean_sampled_finite_change']:+.6f}. This is a positive descriptive local replay-protection result on the methods' own trajectories. It does not override the uncertain A1 retained-loss effect or failed complete repair gate.", '',
        '## Retention failures and limitations', '',
        'Every endpoint is retained, including old A0 after A1, both A0 recurrences, A1 recurrence, B/C/D return averages and final losses. The following table counts failed environments for each endpoint and principal comparison. A B/C/D macro guard is not a guarantee that every constituent is unharmed; individual task/visit curves are retained separately.', '',
        '| Endpoint | Nonempty GEM / nonempty A-GEM | Balanced GEM / balanced A-GEM | Nonempty GEM / balanced GEM | Nonempty GEM / balanced A-GEM |',
        '|---|---:|---:|---:|---:|']
    for endpoint in sorted({r['endpoint'] for r in guards}):
        counts=[sum(r['passed']=='False' for r in guards if r['endpoint']==endpoint and r['comparison']==c['comparison']) for c in comps]
        text.append('| '+endpoint+' | '+' | '.join(f'{x}/12' for x in counts)+' |')
    text += ['', 'These are fresh seeds within a small, previously developed synthetic supervised benchmark. They are not independent task-distribution validation, real-data evidence or a world-model/control result. Statistical non-significance does not establish equivalence; failing a conjunctive guard does not erase a positive effect on another endpoint. Equal expert capacity and replay rules do not imply equal computation or identical sampled IDs along diverged trajectories.', '',
        '**Stopping decision:** publish the complete positive and negative evidence and conclude this final standalone protection experiment. Stage 7A is the next substantive architecture investigation; no additional protection variant is launched. Its four required designs, causal activation, output composition, block-update selection, shared-dependency protection and full resource accounting must be fixed in a separately approved protocol. [Next milestone](STAGE7A_NEXT_MILESTONE.md), [reproduction](REPRODUCE.md), [resources](RESOURCES.md).']
    (ROOT/'REPORT.md').write_text('\n'.join(text)+'\n')
    detail=['# Complete protection diagnostics','',
        'Descriptive results only; these are not additional members of the ten-test success family. “Conflict after” and probe conflict condition on sampled capability states. The parenthesized count is the number of contributing environments for that conditional metric. Actual damage/transfer concern the selected expert over all inactive capability observations. All numeric environment rows, including missing conditions, are preserved in [protection_environments.csv.gz](analysis/protection_environments.csv.gz).','']
    for p in ('balanced','nonempty'):
        for rule in ('sgd','agem','gem'):
            detail += [f'## {p} / {rule}', '', '| Phase | Capability | Eligible | Sample count | Conflict after (n) | Probe conflict (n) | Actual finite probe damage | Positive backward transfer |', '|---|---|---:|---:|---:|---:|---:|---:|']
            for r in pmeans:
                if r['policy']!=p or r['rule']!=rule:continue
                def value(k,percent=True,count=False):
                    if r[k] is None:return '—'
                    result=f"{r[k]*(100 if percent else 1):.2f}"+('%' if percent else '')
                    if count:
                        n=sum(x[k]!='' for x in penvs if x['policy']==p and x['rule']==rule and x['phase']==r['phase'] and int(float(x['capability']))==r['capability'])
                        result+=f' ({n})'
                    return result
                detail.append('| '+' | '.join([r['phase'],['A0','B','C','D','A1'][r['capability']],value('eligibility_fraction'),value('sample_count',False),value('individual_conflict_after',count=True),value('probe_conflict_sampled',count=True),value('actual_probe_damage'),value('positive_backward_transfer')])+' |')
            detail+=['']
    detail += ['## Gradient geometry','', '| Source arm / phase | Retained energy | Relative current descent | Near-zero directions | Mean active constraints |', '|---|---:|---:|---:|---:|']
    for r in gmeans:
        if r['phase'] not in ('all','A1_dormant'):continue
        active='—' if r['active_constraints'] is None else f"{r['active_constraints']:.3f}"
        detail.append(f"| {r['policy']}/{r['rule']} / {r['phase']} | {100*r['retained_energy']:.2f}% | {100*r['current_descent']:.2f}% | {100*r['near_zero']:.2f}% | {active} |")
    (ROOT/'DIAGNOSTICS.md').write_text('\n'.join(detail)+'\n')
    if '--text-only' not in sys.argv:render_figures(env,tests,comps)
    print(json.dumps(dict(report_generated=True,central_criterion=joint,nonempty_repair=repair)),flush=True)


if __name__=='__main__':main()
