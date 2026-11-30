"""Independently reconstruct saved paired estimates/decisions from run summaries."""
import csv
import itertools
import json
import numpy as np
from scipy.stats import t
from .study import BASE,PLAN,read,lock_design,baseline_rows,old
from research.interference_allocation.core import save

def main():
    out=BASE/'reporting';lock=lock_design();envs=[dict(seed=s,group=old.family_metadata(s)[1]) for s in PLAN['environments']];seeds=[e['seed'] for e in envs];groups=np.array([e['group'] for e in envs])
    records=baseline_rows()+[json.loads(x) for x in (out/'runs.jsonl').read_text().splitlines()]
    lookup={(r['identity']['condition'],r['identity']['environment_seed'],r['identity']['initialization_seed'],r['identity']['arm']):r for r in records}
    def values(c,a,m):return np.array([sum(lookup[c,s,i,a]['metrics'][m] for i in PLAN['initializations'])/2 for s in seeds])
    paired=list(csv.DictReader((out/'paired_comparisons.csv').open()));decisions=read(out/'decisions.json');primary={}
    for row in paired:
        c,a,b,m=[row[k] for k in ('condition','candidate','baseline','metric')];x=values(c,a,m);y=values(c,b,m);diff=x-y
        np.testing.assert_allclose([float(row[k]) for k in ('candidate_mean','baseline_mean','difference')],[x.mean(),y.mean(),diff.mean()],rtol=0,atol=1e-14)
        half=t.ppf(.975,5)*np.sqrt(np.sum((diff-diff.mean())**2)/5)/np.sqrt(6)
        np.testing.assert_allclose([float(row[k]) for k in ('difference_t95_low','difference_t95_high')],[diff.mean()-half,diff.mean()+half],rtol=0,atol=1e-12)
        if (y>0).all():
            rel=diff/y
            for level in (90,95):
                half=t.ppf(.5+level/200,5)*np.std(rel,ddof=1)/np.sqrt(6)
                np.testing.assert_allclose([float(row[f'relative_t{level}_{k}']) for k in ('low','high')],[rel.mean()-half,rel.mean()+half],rtol=0,atol=1e-12)
            np.testing.assert_allclose(float(row['relative_harm']),rel.mean(),rtol=0,atol=1e-14)
            # Enumerate all 4^3 stratified resamples independently.
            indices=[np.flatnonzero(groups==g) for g in sorted(set(groups))];samples=[]
            for a0,a1,b0,b1,c0,c1 in itertools.product(indices[0],indices[0],indices[1],indices[1],indices[2],indices[2]):samples.append(np.mean(rel[[a0,a1,b0,b1,c0,c1]]))
            np.testing.assert_allclose([float(row['stratified95_low']),float(row['stratified95_high'])],np.quantile(samples,[.025,.975]),rtol=0,atol=1e-12)
        if m=='mse_primary':primary[c,a,b]=row
    for name,result in decisions.items():
        a,b=name.split('_vs_');joint=[]
        for cell in result['conditions']:
            c=cell['condition'];x=values(c,a,'mse_primary');y=values(c,b,'mse_primary');rel=(x-y)/y;r=primary[c,a,b]
            benefit=rel.mean()<=-.1 and float(r['relative_t95_high'])<0 and sum(x<y)>=4 and all(rel[groups==g].mean()<0 for g in set(groups))
            guards=[]
            for item in cell['protection']:
                d=values(c,a,item['metric'])-values(c,b,item['metric']);baseline=values(c,b,item['metric']);bad=[s for s,z,w in zip(seeds,d,baseline) if z>max(.01,.1*w)]
                assert bad==item['environments_harmed'] and item['pass_gate']==(not bad);guards.append(not bad)
            assert cell['benefit_gate']==bool(benefit) and cell['protection_gate']==all(guards) and cell['joint_benefit']==bool(benefit and all(guards));joint.append(cell['joint_benefit'])
            lo,hi=[float(r[f'relative_t90_{k}']) for k in ('low','high')]
            assert cell['prediction_noninferiority']==(hi<.05) and cell['prediction_equivalence']==(lo>-.05 and hi<.05)
            assert cell['protected_noninferiority']==(hi<.05 and all(guards))
        assert result['joint_benefit_both']==all(joint)
    result=dict(passed=True,paired_rows=len(paired),comparisons=len(decisions),environment_units=6,initializations_averaged_per_environment=2,t_degrees_of_freedom=5,stratified_resamples=64,decision_criteria_reconstructed=True)
    save(BASE/'statistics_verification.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
