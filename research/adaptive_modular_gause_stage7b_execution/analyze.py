"""Prospectively fixed summaries; no policy/threshold selection from outcomes."""
import csv,json
from collections import defaultdict
import numpy as np
from .common import ROOT,CFG,ARCHS,RULES,lines,gzload,save,sha,check_lock
from .statistics import metrics,evaluate
from .model import ROUTES,WIDTHS,PARAMETERS
from research.adaptive_modular_gause_stage5a.environment import rng

def csvwrite(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:path.write_text('');return
    names=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=names,lineterminator='\n');w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})

def summarize(out):
    summary=json.loads((out/'summary.json').read_text());identity=summary['identity']
    trace=list(lines(out/'trace.jsonl.gz'));curves=gzload(out/'curves.json.gz');values=metrics(trace,curves)
    for k,v in values.items():assert v==summary['metrics'][k]
    assert len(trace)==1200
    utilization=[]
    for j in range(len(CFG['architectures'][identity['architecture']]['widths'])):
        usage=np.array([j in r['active_modules'] for r in trace]);changes=np.array([j in r['nonzero_blocks'] for r in trace])
        serving=np.array([float(np.mean([j in ROUTES['G'][r] for r in row['server']])) if identity['architecture']=='G' else float(j in ROUTES[identity['architecture']][row['server']]) for row in trace]);idle=maxidle=0
        example_usage=np.array([sum(j in ROUTES['G'][r] for r in row['winner']) if identity['architecture']=='G' else 16*int(j in row['active_modules']) for row in trace])
        for active in usage[100:]:
            idle=0 if active else idle+1;maxidle=max(maxidle,idle)
        utilization.append(dict(**identity,module=j,opportunities=int(usage.sum()),post_opportunities=int(usage[100:].sum()),actual_changed_commits=int(changes.sum()),
            post_opportunity_fraction=float(usage[100:].mean()),post_serving_fraction=float(serving[100:].mean()),longest_post_idle=maxidle,post_training_example_fraction=float(example_usage[100:].sum()/17600),
            post_training_example_count=int(example_usage[100:].sum()),zero_opportunity=bool(not usage[100:].any()),below_five_percent_examples=bool(example_usage[100:].sum()/17600<.05)))
    route_rows=[]
    for r in range(len(ROUTES[identity['architecture']])):
        route_rows.append(dict(**identity,route=r,training_examples=sum(x['winner'].count(r) if identity['architecture']=='G' else 16*(x['winner']==r) for x in trace),serving_examples=sum(x['server'].count(r) if identity['architecture']=='G' else 16*(x['server']==r) for x in trace)))
    values['consecutive_batch_learning_route_changes']=sum(trace[t]['winner']!=trace[t-1]['winner'] for t in range(101,1200) if t%100) # G batches contain different inputs; this is not fixed-input instability.
    values['projection_fraction']=float(np.mean([r['projected'] for r in trace[100:]]))
    values['mean_replay_examples']=float(np.mean([len(r['sample_ids']) for r in trace[100:]]))
    values['post_serving_learning_disagreement']=float(np.mean([r['server']!=r['winner'] for r in trace[100:]]))
    R=len(summary['initial_matrix']);initial_servers=[min(int(rng(identity['initialization'],8400,s).random()*R),R-1) for s in range(5)]
    versions=[];table={(x['visit'],x['updates']):x for x in curves};last_acquired={};first_seen=set()
    for visit in range(12):
        before=table[visit,0];after=table[visit,100];s=before['capability'];recurrence=s in first_seen
        grid=[0,1,5,20,50,100]
        for kind in ('served','best'):
            levels=[table[visit,u][kind][s] for u in grid]
            versions.append(dict(**identity,visit=visit,capability=s,kind=kind,recurrence=recurrence,
                before=before[kind][s],acquired=after[kind][s],progress=before[kind][s]-after[kind][s],
                recovery_auc=float(np.trapezoid(levels,grid)/100),
                loss_vs_initial=before[kind][s]-(min(x[s] for x in summary['initial_matrix']) if kind=='best' else table[0,0]['served'][s] if identity['architecture']=='G' else summary['initial_matrix'][initial_servers[s]][s]),
                forgetting_since_last_acquisition=None if (s,kind) not in last_acquired else before[kind][s]-last_acquired[s,kind]))
            last_acquired[s,kind]=after[kind][s]
        first_seen.add(s)
    caps=gzload(out/'protection_capabilities.json.gz');interference=[]
    for cap in range(5):
        for phase,start,end in [('all',0,1200),('post_prefix',100,1200),('A1_dormant',500,900)]:
            rows=[r for r in caps if r['capability']==cap and start<=r['t']<end]
            if not rows:continue
            sampled=[r for r in rows if r['sample_count']>0];eligible=[r for r in rows if r['overlap_modules'] or r.get('router_overlap',False)]
            interference.append(dict(**identity,capability=cap,phase=phase,observations=len(rows),overlap_observations=len(eligible),sampled_observations=len(sampled),
                sampled_conflict_fraction=None if not sampled else float(np.mean([r['sampled_conflict'] for r in sampled])),
                probe_conflict_fraction=float(np.mean([r['probe_conflict'] for r in rows])),
                mean_historical_change=float(np.mean([r['historical_change'] for r in rows])),
                mean_positive_damage=float(np.mean([r['positive_damage'] for r in rows])),mean_positive_transfer=float(np.mean([r['positive_transfer'] for r in rows])),
                mean_sampled_finite_change=None if not sampled else float(np.mean([r['sampled_finite_change'] for r in sampled])),
                retrieval_gap_before=float(np.mean([r['retrieval_gap_before'] for r in rows])),retrieval_gap_after=float(np.mean([r['retrieval_gap_after'] for r in rows])),
                mean_block0_change=None if not rows[0]['block_changes'] else float(np.mean([r['block_changes'][0] for r in rows])),
                mean_block1_change=None if not rows[0]['block_changes'] else float(np.mean([r['block_changes'][1] for r in rows])),
                mean_interaction=None if rows[0]['interaction'] is None else float(np.mean([r['interaction'] for r in rows]))))
    removals=gzload(out/'module_removals.json.gz');reuse=[]
    for visit in range(12):
        for kind in (('served','recorded_replay') if identity['architecture']=='G' else ('served','historical')):
            for j in range(len(CFG['architectures'][identity['architecture']]['widths'])):
                rows=[r for r in removals if r['visit']==visit and r['kind']==kind and r['module']==j]
                useful=[r['capability'] for r in rows if r['useful']]
                parents={0 if s==4 else s for s in useful}
                reuse.append(dict(**identity,visit=visit,kind=kind,module=j,capabilities_with_route_use=len(rows),useful_capabilities=len(set(useful)),
                    useful_parents=len(parents),multi_capability=len(set(useful))>=2,multi_parent=len(parents)>=2,
                    mean_removal_cost=None if not rows else float(np.mean([r['removal_cost'] for r in rows]))))
    counters=summary['resources']['learner_counters'];observer=summary['resources']['observer_counters']
    resources=dict(**identity,cpu_seconds=summary['cpu_seconds'],wall_seconds=summary['wall_seconds'],setup_cpu_seconds=summary['setup_cpu_seconds'],
       peak_rss_bytes=summary['resources']['peak_process_rss_bytes'],artifact_bytes=summary['artifact_bytes_before_summary'],
       expert_parameters=CFG['architectures'][identity['architecture']]['expert_parameters'],router_parameters=CFG['architectures'][identity['architecture']]['router_parameters'],total_parameters=PARAMETERS[identity['architecture']],evidence_bytes=14336,
       **counters,**{'observer_'+k:v for k,v in observer.items()},**{'routing_'+k:v for k,v in summary['resources']['routing_work'].items()},
       **{'assessment_routing_'+k:v for k,v in summary['resources']['assessment_routing_work'].items()},**summary['resources']['timings'])
    resources['actual_dense_router_gradient_multiplications']=48*sum(v for k,v in summary['resources']['routing_work'].items() if k.endswith('gate_backward_examples'))
    resources['selected_id_ordering_comparisons']=sum(v for k,v in summary['resources']['routing_work'].items() if k.endswith('top2_examples'))
    return dict(**identity,**values),utilization,route_rows,versions,interference,reuse,resources

def routing_tables(paths):
    distribution=[];drift=[];gradients=[];probe=[]
    for path in paths:
        summary=json.loads((path/'summary.json').read_text());identity=summary['identity']
        if identity['architecture']!='G':continue
        trace=list(lines(path/'trace.jsonl.gz'));curves=gzload(path/'curves.json.gz');geo=np.load(path/'gradient_geometry.npz')
        for s in range(5):
            rows=[r for r in trace if r['capability']==s];ids=np.concatenate([r['prediction_routes'] for r in rows]);p=np.concatenate([r['prediction_probabilities'] for r in rows]);pairs=np.array(ROUTES['G'])[ids]
            mass=np.zeros(4)
            for j in range(4):mass[j]=np.sum(np.where(pairs==j,p,0))
            distribution.append(dict(**identity,capability=s,examples=len(ids),pair_counts=np.bincount(ids,minlength=6).tolist(),module_counts=np.bincount(pairs.ravel(),minlength=4).tolist(),probability_mass=mass.tolist(),
                mean_entropy=float(np.mean(-np.sum(p*np.log(np.maximum(p,np.finfo(float).tiny)),axis=1)))))
        for row in gzload(path/'protection_capabilities.json.gz'):drift.append(dict(**identity,**row))
        for j in range(120):
            gradients.append(dict(**identity,t=(j+1)*10,current_gate_gradient_norm=float(np.linalg.norm(geo['g'][j,392:])),reference_gate_gradient_norm=float(np.linalg.norm(geo['memory'][j,392:])),
                raw_gate_direction_norm=float(np.linalg.norm(geo['raw'][j,392:])),applied_gate_direction_norm=float(np.linalg.norm(geo['applied'][j,392:])),
                gate_parameter_step_norm=float(.03*np.linalg.norm(geo['applied'][j,392:]))))
        for row in curves:
            for s,diag in enumerate(row['routing']):probe.append(dict(**identity,t=row['t'],visit=row['visit'],updates=row['updates'],**diag,
                served_loss=row['served'][s],best_weighted_fixed_loss=row['best'][s],signed_dynamic_minus_fixed=row['served'][s]-row['best'][s],
                best_unweighted_fixed_loss=float(np.array(row['unweighted_losses'])[:,s].min()),dynamic_beats_fixed=bool(row['served'][s]<row['best'][s])))
    for name,rows in [('routing_distribution',distribution),('router_drift',drift),('router_gradients',gradients),('routing_probes',probe)]:csvwrite(ROOT/f'analysis/{name}.csv',rows)

def average_initializations(all_runs):
    grouped=defaultdict(list)
    for r in all_runs:grouped[r['architecture'],r['rule'],r['environment']].append(r)
    envrows=[];identity=('architecture','rule','environment','initialization')
    for (a,rule,e),rows in sorted(grouped.items()):
        assert len(rows)==2 and sorted(r['initialization'] for r in rows)==CFG['initializations']
        out=dict(architecture=a,rule=rule,environment=e)
        out.update({k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in identity});envrows.append(out)
    return envrows

def main():
    check_lock();all_runs=[];tables=[[] for _ in range(6)];expected=[]
    for e in CFG['environments']:
        for i in CFG['initializations']:
            for a in ARCHS:
                for rule in RULES:expected.append(ROOT/f'results/reporting/e{e}_i{i}_{a}_{rule}')
    assert len(expected)==384 and len(list((ROOT/'results/reporting').iterdir()))==384
    for p in expected:
        result=summarize(p);all_runs.append(result[0])
        for j,values in enumerate(result[1:]):tables[j].extend(values if isinstance(values,list) else [values])
    envrows=average_initializations(all_runs)
    stats=evaluate(envrows)
    routing_tables(expected)
    save(ROOT/'analysis/runs.json',all_runs);save(ROOT/'analysis/environments.json',envrows);save(ROOT/'analysis/statistics.json',stats)
    for name,rows in [('runs',all_runs),('environments',envrows),*stats.items(),*zip(('utilization','route_usage','version_curves','interference','reuse','resources'),tables)]:csvwrite(ROOT/f'analysis/{name}.csv',rows)
    csvwrite(ROOT/'analysis/guard_failures.csv',[r for r in stats['guards'] if not r['passed']])
    save(ROOT/'analysis/analysis_manifest.json',{p.name:sha(p) for p in sorted((ROOT/'analysis').iterdir()) if p.name!='analysis_manifest.json'})
    print(json.dumps(dict(runs=len(all_runs),environments=len(envrows),tests=len(stats['tests']),guards=len(stats['guards']))),flush=True)
if __name__=='__main__':main()
