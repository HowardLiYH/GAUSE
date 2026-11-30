"""Post-result descriptive scope check; does not alter primary gates/candidates."""
import gzip,json
from collections import defaultdict
import numpy as np
from .scan import ROOT,save
from .summarize import csvwrite,environment_means

def main():
    rows={};maps=[]
    for r in map(json.loads,gzip.open(ROOT/'results/raw/matching.jsonl.gz','rt')):
        if r['primary']:
            key=(r['environment'],r['initialization'],r['rule'],r['t']);rows[key]=r;maps.append(r)
    sums=defaultdict(lambda:np.zeros(5));map_sums=defaultdict(lambda:np.zeros(5))
    for r in map(json.loads,gzip.open(ROOT/'results/raw/competence.jsonl.gz','rt')):
        key=(r['environment'],r['initialization'],r['rule'],r['t'])
        if key not in rows or r['capability'] not in rows[key]['pointers']:continue
        for x in r['candidates']:
            g=sums[key[:3]+(x['estimator'],)];g+=np.array([1,x['selection_regret'],x['wrong'],x['gap_abs_error'],sum(x['absolute_errors'])/2])
    for r in maps:
        for x in r['candidates']:
            changed=x['selected_map']!=r['incumbent'];switch=.1*sum(a!=b for a,b in zip(x['selected_map'],r['incumbent']))/4
            incumbent_index=next(i for i,y in enumerate([[0,0,1,1],[0,1,0,1],[0,1,1,0],[1,0,0,1],[1,0,1,0],[1,1,0,0]]) if y==r['incumbent'])
            # Reference data-loss change excludes switch cost; switch penalty recorded separately.
            reference_risk_change=x['reference_selected_cost']-switch-r['reference_costs'][incumbent_index]
            g=map_sums[(r['environment'],r['initialization'],r['rule'],x['estimator'])]
            g+=np.array([1,changed,switch,reference_risk_change,x['assignment_regret']])
    out=[];mout=[]
    for k,v in sorted(sums.items()):out.append(dict(zip(('environment','initialization','rule','estimator'),k),n=int(v[0]),selection_regret=v[1]/v[0],ranking_error=v[2]/v[0],gap_MAE=v[3]/v[0],absolute_MAE=v[4]/v[0]))
    for k,v in sorted(map_sums.items()):mout.append(dict(zip(('environment','initialization','rule','estimator'),k),n=int(v[0]),changed_fraction=v[1]/v[0],switch_penalty=v[2]/v[0],reference_risk_change=v[3]/v[0],regret=v[4]/v[0]))
    ce=environment_means(out,('environment','rule','estimator'));me=environment_means(mout,('environment','rule','estimator'))
    csvwrite(ROOT/'results/tables/same_pointer_selection.csv',ce);csvwrite(ROOT/'results/tables/map_cost_decomposition.csv',me)
    save(ROOT/'results/secondary_scope.json',dict(label='Post-result descriptive scope/decomposition check, not used for candidate choice or gates.',
        same_pointer_selection=[dict(rule=rule,estimator=est,selection_regret=float(np.mean([x['selection_regret'] for x in ce if x['rule']==rule and x['estimator']==est]))) for rule in ('sgd','agem') for est in ('A_EMA','B_discovery','C_phase','D_blend')]))
if __name__=='__main__':main()
