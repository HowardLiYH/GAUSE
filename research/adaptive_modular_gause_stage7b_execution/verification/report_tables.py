"""Presentation-only averages of prospectively specified, already exported fields.
No new hypothesis test, endpoint, trained trajectory or decision threshold.
"""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def table(name):return list(csv.DictReader((ROOT/f'analysis/{name}.csv').open()))
def avg(rows,key):return float(np.mean([float(r[key]) for r in rows]))
def trajectory_mean(rows,key,boolean=False):
    groups=defaultdict(list)
    for r in rows:
        if r[key]=='':continue
        value=float(r[key]=='True') if boolean else float(r[key]);groups[r['environment'],r['initialization']].append(value)
    return float(np.mean([np.mean(v) for v in groups.values()])) if groups else None
stats=json.loads((ROOT/'analysis/statistics.json').read_text());env=json.loads((ROOT/'analysis/environments.json').read_text())
util=table('utilization');resources=table('resources');probes=table('routing_probes');drift=table('router_drift');reuse=table('reuse')
report=dict(arms=[],guard_types=[],g_diagnostics=[])
for rule in ('sgd','agem'):
    for a in 'ABCDEFHG':
        rows=[r for r in env if r['architecture']==a and r['rule']==rule];rr=[r for r in resources if r['architecture']==a and r['rule']==rule]
        result=dict(architecture=a,rule=rule,**{k:avg(rows,k) for k in ('mse_primary','mse_total','A0_first_acquired','A1_first_acquired','A1_before_return','A1_before_return_best','mean_replay_examples')})
        result.update({k:avg(rr,k) for k in ('cpu_seconds','prediction_cpu_seconds','learning_cpu_seconds','assessment_cpu_seconds','observer_cpu_seconds','quality_scoring_nested_cpu_seconds')});report['arms'].append(result)
    u=[r for r in util if r['architecture']=='G' and r['rule']==rule]
    p=[r for r in probes if r['rule']==rule and r['visit']=='11' and r['updates']=='100'];assert len(p)==120
    d=[r for r in drift if r['rule']==rule and int(r['t'])>=100];sampled=[r for r in d if int(r['sample_count'])>0]
    helpful=[r for r in reuse if r['architecture']=='G' and r['rule']==rule and r['visit']=='11' and r['kind']=='served']
    report['g_diagnostics'].append(dict(rule=rule,
        final_served=avg(p,'served_loss'),final_weighted_fixed=avg(p,'best_weighted_fixed_loss'),final_unweighted_fixed=avg(p,'best_unweighted_fixed_loss'),
        final_dynamic_beats_fixed_fraction=float(np.mean([r['dynamic_beats_fixed']=='True' for r in p])),
        final_mean_target_served=avg(p,'mean_target_served'),final_mean_target_fixed=avg(p,'mean_target_fixed'),final_mean_target_oracle=avg(p,'mean_target_input_oracle'),
        final_noisy_oracle=avg(p,'noisy_input_oracle'),final_noise_selection_excess=avg(p,'noise_selection_excess'),final_selected_entropy=avg(p,'probability_entropy'),
        final_distinct_pairs=float(np.mean([sum(x>0 for x in json.loads(r['route_counts'])) for r in p])),
        zero_use_fraction=float(np.mean([r['zero_opportunity']=='True' for r in u])),below_five_percent_example_fraction=float(np.mean([r['below_five_percent_examples']=='True' for r in u])),
        mean_batch_union_opportunity_fraction=avg(u,'post_opportunity_fraction'),mean_longest_idle=avg(u,'longest_post_idle'),maximum_longest_idle=max(int(r['longest_post_idle']) for r in u),
        final_multi_parent_useful_module_fraction=float(np.mean([r['multi_parent']=='True' for r in helpful])),
        mean_route_flip_fraction=trajectory_mean(d,'route_flip_fraction'),mean_logit_margin=trajectory_mean(d,'mean_logit_margin'),
        mean_gate_only_change=trajectory_mean(d,'gate_only_change'),mean_expert_only_change=trajectory_mean(d,'expert_only_change'),mean_interaction=trajectory_mean(d,'interaction'),mean_total_change=trajectory_mean(d,'historical_change'),
        mean_positive_damage=trajectory_mean(d,'positive_damage'),mean_positive_transfer=trajectory_mean(d,'positive_transfer'),
        mean_recorded_current_disagreement=trajectory_mean(d,'recorded_current_route_disagreement'),mean_recorded_same_pair_probability_drift=trajectory_mean(d,'recorded_probability_discrepancy_same_pair'),
        individual_sample_conflict_fraction=trajectory_mean(sampled,'sampled_conflict',True),independent_probe_conflict_fraction=trajectory_mean(d,'probe_conflict',True),
        mean_sampled_finite_change=trajectory_mean(sampled,'sampled_finite_change')))
for c in stats['comparisons']:
    rows=[r for r in stats['guards'] if r['comparison']==c['comparison']]
    row=dict(comparison=c['comparison'])
    for kind,best in [('served',False),('best',True)]:
        rr=[r for r in rows if r['endpoint'].endswith('_best')==best];assert len(rr)==120
        row[kind+'_failed_rows']=sum(not r['passed'] for r in rr);row[kind+'_failed_environments']=len({r['environment'] for r in rr if not r['passed']})
    report['guard_types'].append(row)
(ROOT/'analysis/report_descriptives.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
