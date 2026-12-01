"""Magnitude and membership presentation from already-recorded offline quantities."""
import json
from collections import defaultdict
import numpy as np
from scipy.stats import t as student
from .common import ROOT,save
from .analyze import readcsv,writecsv
def main():
    runs=[];full=[]
    for path in sorted((ROOT/'results/offline').iterdir()):
        summary=json.loads((path/'summary.json').read_text());i=summary['identity'];rr=readcsv(path/'capabilities.csv.gz')
        for phase in ('all','A1_dormant'):
            for cap in range(5):
                rows=[r for r in rr if r['capability']==cap and r['sampled'] and (phase=='all' or r['phase']==phase)]
                if not rows:continue
                a=np.array([-.03*r['q_dot_agem'] for r in rows]);g=np.array([-.03*r['q_dot_gem'] for r in rows])
                runs.append(dict(**i,phase=phase,capability=cap,count=len(rows),agem_first_order_change=float(a.mean()),gem_first_order_change=float(g.mean()),
                    paired_first_order_change=float((g-a).mean()),agem_positive_harm=float(np.maximum(a,0).mean()),gem_positive_harm=float(np.maximum(g,0).mean()),
                    paired_positive_harm_change=float((np.maximum(g,0)-np.maximum(a,0)).mean()),actual_finite_probe_change=float(np.mean([r['probe_delta'] for r in rows])),
                    actual_finite_population_change=float(np.mean([r['population_delta'] for r in rows]))))
        full.extend(readcsv(path/'full_trace_counts.csv.gz'))
    groups=defaultdict(list)
    for r in runs:groups[r['policy'],r['rule'],r['environment'],r['phase'],r['capability']].append(r)
    envs=[]
    for key,rr in sorted(groups.items()):
        envs.append(dict(zip(('policy','rule','environment','phase','capability'),key),**{k:float(np.mean([r[k] for r in rr])) for k in ('count','agem_first_order_change','gem_first_order_change','paired_first_order_change','agem_positive_harm','gem_positive_harm','paired_positive_harm_change','actual_finite_probe_change','actual_finite_population_change')}))
    groups=defaultdict(list)
    for r in envs:groups[r['policy'],r['rule'],r['phase'],r['capability']].append(r)
    summaries=[]
    for key,rr in sorted(groups.items()):
        out=dict(zip(('policy','rule','phase','capability'),key));out['metrics']={}
        for k in ('agem_first_order_change','gem_first_order_change','paired_first_order_change','agem_positive_harm','gem_positive_harm','paired_positive_harm_change','actual_finite_probe_change','actual_finite_population_change'):
            a=np.array([r[k] for r in rr]);se=float(a.std(ddof=1)/np.sqrt(len(a)));d=student.ppf(.975,len(a)-1)*se
            out['metrics'][k]=dict(mean=float(a.mean()),lower=float(a.mean()-d),upper=float(a.mean()+d),negative_environments=int(np.sum(a<0)),n=len(a))
        summaries.append(out)
    save(ROOT/'analysis/magnitude_summaries.json',summaries);writecsv(ROOT/'analysis/magnitude_environments.csv.gz',envs)
    membership=[]
    for p in ('balanced','nonempty'):
        for rule in ('sgd','agem'):
            rr=[r for r in full if r['policy']==p and r['rule']==rule and r['phase']=='A1_dormant' and r['capability']==4]
            membership.append(dict(policy=p,rule=rule,source_trajectories=24,dormant_steps=sum(r['inactive_steps'] for r in rr),
                eligible_steps=sum(r['eligible_steps'] for r in rr),actual_sampled_steps=sum(r['actual_sampled_steps'] for r in rr),actual_sampled_examples=sum(r['actual_sampled_examples'] for r in rr)))
    save(ROOT/'analysis/full_A1_membership.json',membership)
    print(json.dumps(dict(membership=membership,magnitudes=[r for r in summaries if r['phase']=='A1_dormant' and r['capability']==4])),flush=True)
if __name__=='__main__':main()
