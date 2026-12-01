"""Prespecified endpoint inference and clearly descriptive protection measurements."""
import json
from collections import defaultdict
import numpy as np
from research.adaptive_modular_gause_stage5c.metrics import summarize
from research.adaptive_modular_gause_stage5c.analyze import aggregate,csvwrite
from research.adaptive_modular_gause_stage6a.analyze import readcsv
from .common import ROOT,save,gzjson,check_lock
from .statistics import evaluate


def diagnostics(paths):
    runrows=[];geometry=[];obs=defaultdict(int)
    for path in paths:
        summary=json.loads((path/'summary.json').read_text());identity=summary['identity']
        for key,value in summary['observer_counts'].items():obs[key]+=value
        rows=readcsv(path/'protection_capabilities.csv.gz');states=readcsv(path/'protection_states.csv.gz')
        for phase in ['all']+sorted({r['phase'] for r in rows}):
            for cap in range(5):
                group=[r for r in rows if r['capability']==cap and (phase=='all' or r['phase']==phase)]
                if not group:continue
                sampled=[r for r in group if r['sampled']];eligible=[r for r in group if r['eligible']]
                compatible=[r for r in sampled if not r['sampled_conflict_after']]
                probe_compatible=[r for r in group if not r['probe_conflict']]
                metrics={
                    'eligibility_fraction':[r['eligible'] for r in group],
                    'eligible_missing_sample':[not r['sampled'] for r in eligible],
                    'sample_count':[r['sample_count'] for r in sampled],
                    'individual_conflict_before':[r['sampled_conflict_before'] for r in sampled],
                    'individual_conflict_after':[r['sampled_conflict_after'] for r in sampled],
                    'aggregate_cancellation':[r['aggregate_cancellation'] for r in sampled],
                    'probe_conflict_sampled':[r['probe_conflict'] for r in sampled],
                    'sample_compatible_probe_conflict':[r['probe_conflict'] for r in compatible],
                    'sample_compatible_sample_damage':[r['sampled_finite_damage'] for r in compatible],
                    'sample_compatible_probe_damage':[r['probe_finite_damage'] for r in compatible],
                    'probe_compatible_probe_damage':[r['probe_finite_damage'] for r in probe_compatible],
                    'actual_probe_damage':[r['probe_finite_damage'] for r in group],
                    'positive_backward_transfer':[r['positive_backward_transfer'] for r in group],
                    'mean_probe_change':[r['probe_change'] for r in group],
                    'mean_population_change':[r['population_change'] for r in group],
                    'holder_matches_best':[r['holder_matches_best'] for r in group],
                    'positive_first_order_probe_harm':[max(0.,-.03*r['q_dot_after']) for r in sampled]}
                runrows.append(dict(**identity,phase=phase,capability=cap,observations=len(group),sampled_observations=len(sampled),
                    **{k:float(np.mean(v)) if v else None for k,v in metrics.items()}))
        for phase in ['all']+sorted({r['phase'] for r in states}):
            group=[r for r in states if phase=='all' or r['phase']==phase]
            row=dict(**identity,phase=phase,observations=len(group))
            for key in ('retained_energy','current_descent','near_zero','active_constraints','sample_size','eligible_capabilities','individual_conflicts_after','aggregate_cancellation_any'):
                values=[r[key] for r in group if r[key] is not None];row[key]=float(np.mean(values)) if values else None
            geometry.append(row)
    def grouped_means(records,keys):
        groups=defaultdict(list)
        for row in records:groups[tuple(row[k] for k in keys)].append(row)
        output=[];identity_keys={'family','environment','initialization','condition','policy','rule','phase','capability'}
        for key,group in sorted(groups.items()):
            row=dict(zip(keys,key))
            for metric in group[0]:
                if metric in identity_keys:continue
                values=[r[metric] for r in group if isinstance(r[metric],(int,float,bool))]
                row[metric]=float(np.mean(values)) if values else None
            output.append(row)
        return output
    env=grouped_means(runrows,['policy','rule','environment','phase','capability'])
    envg=grouped_means(geometry,['policy','rule','environment','phase'])
    return runrows,env,grouped_means(env,['policy','rule','phase','capability']),envg,grouped_means(envg,['policy','rule','phase']),dict(obs)


def main():
    check_lock();paths=sorted((ROOT/'results/reporting').iterdir());assert len(paths)==144
    runs=[];episodes=[];acquisition=[];coverage=[];versions=[];curves=[];resources=[]
    for path in paths:
        run,ep,ac,co,ve,cu=summarize(path);table={(r['visit'],r['updates']):r for r in cu}
        for suffix,key in (('','served'),('_best','best')):
            run['metrics']['A1_first_acquisition'+suffix]=table[4,100][key][4]
            run['metrics']['A1_dormant_forgetting'+suffix]=table[9,0][key][4]-table[4,100][key][4]
        runs.append(run);episodes.extend(ep);acquisition.extend(ac);coverage.extend(co);versions.extend(ve)
        for r in cu:
            for cap in range(5):curves.append(dict(**run['identity'],visit=r['visit'],updates=r['updates'],t=r['t'],active_capability=r['capability'],capability=cap,
                expert0=r['losses'][0][cap],expert1=r['losses'][1][cap],served=r['served'][cap],best=r['best'][cap]))
        summary=json.loads((path/'summary.json').read_text())
        resources.append(dict(**run['identity'],cpu_seconds=summary['cpu_seconds'],**run['resources'],**{'observer_'+k:v for k,v in summary['observer_counts'].items()}))
    env=aggregate(runs);tests,comparisons,pairs,guards=evaluate(env)
    out=ROOT/'analysis';gzjson(out/'run_metrics.json.gz',runs);csvwrite(out/'environment_metrics.csv',env)
    save(out/'tests.json',tests);save(out/'comparisons.json',comparisons)
    for name,rows in [('paired_environments',pairs),('retention_guards',guards),('expert_acquisition',acquisition),('ownership_episodes',episodes),('capability_coverage',coverage),('version_recovery',versions),('probe_curves',curves),('resources',resources)]:csvwrite(out/(name+'.csv.gz'),rows)
    groups=defaultdict(list)
    for row in env:groups[row['policy'],row['rule']].append(row)
    means=[]
    for (policy,rule),rows in sorted(groups.items()):
        means.append(dict(policy=policy,rule=rule,**{k:float(np.mean([r[k] for r in rows])) for k in rows[0]
            if k not in ('policy','rule','condition','family','environment')}))
    save(out/'group_means.json',means)
    dr,de,dm,dge,dgm,obs=diagnostics(paths)
    for name,rows in [('protection_runs',dr),('protection_environments',de),('geometry_environments',dge)]:csvwrite(out/(name+'.csv.gz'),rows)
    save(out/'protection_means.json',dm);save(out/'geometry_means.json',dgm)
    save(out/'analysis_summary.json',dict(reporting_trajectories=144,environment_rows=len(env),tests=len(tests),guard_rows=len(guards),
        diagnostic_states=144*120,observer_counts=obs,principal_comparisons=4,
        central_nonempty_repair_and_advantage=bool(comparisons[0]['retention_led_protection_repair'] and comparisons[3]['joint_prediction_retention_success']),
        next_milestone='Stage 7A architecture; no further standalone protection sweep'))
    print(json.dumps(dict(trajectories=144,comparisons=comparisons)),flush=True)


if __name__=='__main__':main()
