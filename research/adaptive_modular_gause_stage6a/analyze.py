"""Descriptive offline summaries; no stage-success hypothesis is retrofitted."""
import csv,gzip,json
from collections import defaultdict
import numpy as np
from scipy.stats import t as student
from .common import ROOT,save
def readcsv(p):
    with gzip.open(p,'rt') as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        for k,v in r.items():
            if v=='':r[k]=None
            elif v in ('True','False'):r[k]=v=='True'
            else:
                try:r[k]=float(v)
                except ValueError:pass
    return rows
def writecsv(p,rows):
    opener=gzip.open if str(p).endswith('.gz') else open
    with opener(p,'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n');w.writeheader();w.writerows(rows)
def mean(rows,key):
    vals=[r[key] for r in rows if r[key] is not None];return float(np.mean(vals)) if vals else None
def frac(rows,predicate):return sum(bool(predicate(r)) for r in rows)/len(rows) if rows else None
def cap_metrics(rr):
    sampled=[r for r in rr if r['sampled']];eligible=[r for r in rr if r['eligible']];compat=[r for r in sampled if not r['sampled_conflict_agem']]
    actual_compat=[r for r in sampled if not r['sampled_conflict_actual']];qcompat=[r for r in rr if not r['probe_conflict_actual']]
    cancel=[r for r in sampled if r['sampled_conflict_agem']]
    return dict(observations=len(rr),eligible_count=len(eligible),sampled_count=len(sampled),cancellation_count=len(cancel),
        eligibility_fraction=frac(rr,lambda r:r['eligible']),eligible_missing_sample_fraction=frac(eligible,lambda r:not r['sampled']),
        mean_sample_count=mean(sampled,'sample_count'),mean_sample_fraction=mean(sampled,'sample_fraction'),mean_sample_age=mean(sampled,'sample_max_age'),
        single_batch_replay_fraction=frac(sampled,lambda r:r['sample_distinct_batches']==1),protection_best_agreement=mean(rr,'protection_matches_best'),
        ordinary_individual_conflict=mean(sampled,'sampled_conflict_before'),aggregate_cancellation=mean(sampled,'sampled_conflict_agem'),
        cancellation_probe_confirmation=mean(cancel,'probe_conflict_agem'),sample_compatible_probe_conflict=mean(compat,'probe_conflict_agem'),
        probe_conflict_agem=mean(sampled,'probe_conflict_agem'),probe_conflict_gem=mean(sampled,'probe_conflict_gem'),
        actual_probe_conflict=mean(rr,'probe_conflict_actual'),actual_finite_probe_damage=mean(rr,'finite_probe_damage'),actual_positive_backward_transfer=mean(rr,'finite_probe_transfer'),
        sample_compatible_sampled_finite_damage=mean(actual_compat,'sampled_finite_damage'),sample_compatible_probe_finite_damage=mean(actual_compat,'finite_probe_damage'),
        probe_compatible_probe_finite_damage=mean(qcompat,'finite_probe_damage'),
        mean_probe_loss_change=mean(rr,'probe_delta'),mean_population_loss_change=mean(rr,'population_delta'),
        mean_first_order_probe_change=-.03*mean(rr,'q_dot_actual'),population_damage_fraction=frac(rr,lambda r:r['population_delta']>1e-10*max(1,r['population_before'])))
def aggregate(rows,idkeys):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in idkeys)].append(r)
    result=[]
    excluded={'environment','initialization','family','condition','policy','rule','phase','capability'}
    for key,rr in sorted(groups.items()):
        record=dict(zip(idkeys,key))
        for k in rr[0]:
            if k in excluded or k in idkeys:continue
            vals=[r[k] for r in rr if isinstance(r[k],(int,float,bool))]
            record[k]=float(np.mean(vals)) if vals else None
        result.append(record)
    return result
def main():
    out=ROOT/'analysis';out.mkdir(exist_ok=True);capruns=[];stateruns=[];acquisition=[];full=[];totals=defaultdict(int)
    paths=sorted((ROOT/'results/offline').iterdir());assert len(paths)==96
    for path in paths:
        summary=json.loads((path/'summary.json').read_text());i=summary['identity'];acquisition.append(dict(**i,**summary['acquisition']))
        for k,v in summary['observer_counts'].items():totals[k]+=v
        rows=readcsv(path/'capabilities.csv.gz');states=readcsv(path/'states.csv.gz');full.extend(readcsv(path/'full_trace_counts.csv.gz'))
        for phase in ['all']+sorted({r['phase'] for r in rows}):
            for cap in sorted({r['capability'] for r in rows}):
                rr=[r for r in rows if r['capability']==cap and (phase=='all' or r['phase']==phase)]
                if rr:capruns.append(dict(**i,phase=phase,capability=int(cap),**cap_metrics(rr)))
        for phase in ['all']+sorted({r['phase'] for r in states}):
            rr=[r for r in states if phase=='all' or r['phase']==phase]
            stateruns.append(dict(**i,phase=phase,states=len(rr),**{k:mean(rr,k) for k in ('eligible_capabilities','sample_size','cancellation_any','agem_energy','gem_energy','agem_descent','gem_descent','gem_near_zero','active_constraints','positive_multipliers','candidates_tested')}))
    envcaps=aggregate(capruns,['policy','rule','environment','phase','capability']);envstates=aggregate(stateruns,['policy','rule','environment','phase'])
    groups=defaultdict(list)
    for r in envcaps:groups[r['policy'],r['rule'],r['phase'],r['capability']].append(r)
    summaries=[]
    for (policy,rule,phase,cap),rr in sorted(groups.items()):
        row=dict(policy=policy,rule=rule,phase=phase,capability=cap,environments=len(rr),metrics={})
        for k in rr[0]:
            if k in ('policy','rule','phase','capability','environment'):continue
            values=np.array([r[k] for r in rr if r[k] is not None]);n=len(values)
            if not n:continue
            se=values.std(ddof=1)/np.sqrt(n) if n>1 else 0.;delta=student.ppf(.975,n-1)*se if n>1 else 0.
            row['metrics'][k]=dict(mean=float(values.mean()),lower=float(values.mean()-delta),upper=float(values.mean()+delta),n=n)
        summaries.append(row)
    for name,rows in (('run_capabilities',capruns),('environment_capabilities',envcaps),('run_geometry',stateruns),('environment_geometry',envstates),('full_trace_membership',full)):
        writecsv(out/(name+'.csv.gz'),rows)
    save(out/'capability_summaries.json',summaries);save(out/'geometry_means.json',aggregate(envstates,['policy','rule','phase']));save(out/'acquisition.json',acquisition)
    save(out/'summary.json',dict(source_trajectories=96,saved_state_updates=96*119,source_training_updates_inspected=96*1200,new_committed_updates=0,
        current_minibatches_reconstructed=96*119,environment_units=12,initializations_per_environment=2,observer_counts=dict(totals),
        uncertainty='Descriptive t intervals across environment means; no checkpoint pseudo-replication or confirmatory causal claim.'))
    print(json.dumps(dict(source_trajectories=96,states=96*119,new_training_updates=0)),flush=True)
if __name__=='__main__':main()
