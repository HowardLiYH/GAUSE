"""Post-hoc description of existing C/F traces and checkpoints; no refitting or probes."""
import gzip,json,pickle
from pathlib import Path
import numpy as np
import learner
from data import ROOT,CACHE

def main():
    rows=[]
    for rule in ['sgd','agem']:
        for order in range(811001,811013):
            for init in [819001,819002]:
                stem=lambda a:f'{a}_{rule}_o{order}_i{init}_lr0.03'
                a=json.loads((ROOT/'results/reporting'/(stem('C')+'.json')).read_text());b=json.loads((ROOT/'results/reporting'/(stem('F')+'.json')).read_text())
                counts=np.array(a['cell_counts']);cold=0.;rest=0.;disagreements=[0,0];seen=set();returns=set();current=-1;half=0
                with gzip.open(ROOT/'results/reporting'/(stem('C')+'.jsonl.gz'),'rt') as fa,gzip.open(ROOT/'results/reporting'/(stem('F')+'.jsonl.gz'),'rt') as fb:
                    for la,lb in zip(fa,fb):
                        ca=json.loads(la);fbrow=json.loads(lb);c=ca['context'];first=c not in seen
                        if c!=current:
                            half=1 if c in seen else 0;current=c;seen.add(c)
                        assert ca['ids']==fbrow['ids'] and ca['labels']==fbrow['labels']
                        if ca['step']<32:continue
                        y=np.array(ca['labels']);pa=np.array(ca['predicted_classes']);pb=np.array(fbrow['predicted_classes'])
                        contribution=float(np.sum(((pa!=y).astype(int)-(pb!=y).astype(int))/counts[c,half,y])*100/220)
                        if first:cold+=contribution
                        else:rest+=contribution
                        disagreements[0 if first else 1]+=int(np.count_nonzero(pa!=pb))
                cstate=pickle.loads((CACHE/'checkpoints/reporting'/(stem('C')+'.pkl')).read_bytes())
                fstate=pickle.loads((CACHE/'checkpoints/reporting'/(stem('F')+'.pkl')).read_bytes())
                delta=cstate.head.theta.astype(float)-fstate.head.theta.astype(float)
                route_diff=[]
                for i,(sa,sb) in enumerate(zip(a['snapshots'],b['snapshots'])):
                    for aa,bb in zip(sa['buckets'],sb['buckets']):
                        if aa['served_route']!=0 or bb['served_route']!=0:route_diff.append(dict(snapshot=i,bucket=aa['context']+1,C=aa['served_route'],F=bb['served_route'],observed=aa['observed']))
                rows.append(dict(rule=rule,order=order,initialization=init,first_observed_context_packet_contribution_pp=cold,other_packet_contribution_pp=rest,
                                 prediction_disagreements_first_packet=disagreements[0],prediction_disagreements_other_packets=disagreements[1],
                                 final_parameter_max_abs_difference=float(np.max(np.abs(delta))),final_parameter_l2_difference=float(np.linalg.norm(delta)),
                                 nonzero_serving_routes_at_snapshots=route_diff))
    summary={rule:{key:float(np.mean([r[key] for r in rows if r['rule']==rule])) for key in ['first_observed_context_packet_contribution_pp','other_packet_contribution_pp','prediction_disagreements_first_packet','prediction_disagreements_other_packets','final_parameter_max_abs_difference','final_parameter_l2_difference']} for rule in ['sgd','agem']}
    (ROOT/'analysis/saved_CF_comparison.json').write_text(json.dumps(dict(posthoc_descriptive=True,no_new_fitting_or_evaluation=True,summary=summary,rows=rows),indent=2)+'\n')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
