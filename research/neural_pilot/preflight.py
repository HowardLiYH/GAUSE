"""Separate-development learnability, interference, heterogeneity and CPU checks."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import json,time
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np
from .core import Config,Stream,initialize,activation_mask,forward,gradient,normalized_target,with_label,simulate,rng

OUT=Path(__file__).resolve().parent/'results/preflight'
PLAN={'environment_seeds':[9101,9102,9103],'initialization_seed':3301,'learning_rates':[.01,.03,.1],
      'single_task_updates':200,'eval_examples':2048,'learning_criterion':'every model/family mean MSE <= .70 of zero-predictor MSE',
      'interference_criterion':'shared monolith median old-task increase >= .05 and increase > 0 in >=2/3 environments',
      'heterogeneity_criterion':'at least one family absolute normalized MSE gap >= .05 with same sign in >=2/3 environments, and family-gap interaction >= .05',
      'stability_criterion':'finite final MSE, no fit > 5 times zero baseline, <=1% clipped updates overall',
      'budget_cpu_seconds':7200,'reporting_runs':144,'maximum_development_candidates_per_tunable_arm':6,
      'generator':'sin(1.5 projection), centered absolute projection; analytic unit variance; same-family direction offsets .25 radians',
      'generator_revisions':0}

def fit(theta,mask,stream,r,lr,seed,steps=200):
    random=rng(seed,400+r)
    clipped=0
    for t in range(steps):
        x=random.normal(size=(16,8));z=with_label(x,r)
        y=normalized_target(x,stream.directions[r],stream.family[r])+.1*random.normal(size=16)
        g=gradient(theta,z,y,mask);norm=np.linalg.norm(g)
        if norm>10:g*=10/norm;clipped+=1
        theta-=lr*g
    return theta,clipped

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plan_path=OUT/'plan.json'
    if plan_path.exists():assert json.loads(plan_path.read_text())==PLAN
    else:plan_path.write_text(json.dumps(PLAN,indent=2)+'\n')
    if (OUT/'results.json').exists():
        print((OUT/'results.json').read_text());return
    start=time.process_time(); rows=[]
    kinds=[('tanh16','homogeneous',False,0),('relu16','heterogeneous',False,1),
           ('tanh32','homogeneous',True,0),('mixed32','heterogeneous',True,0)]
    for lr in PLAN['learning_rates']:
        for es in PLAN['environment_seeds']:
            stream=Stream(es,False,replace(Config(),eval_size=2048))
            for label,arch,mono,identity in kinds:
                mask=activation_mask(arch,mono,identity)
                for r in range(4):
                    theta=initialize(3301,arch,mono,identity)
                    baseline=float(np.mean(stream.ey[r]**2))
                    initial=float(np.mean((forward(theta,stream.ez[r],mask)-stream.ey[r])**2))
                    theta,nclip=fit(theta,mask,stream,r,lr,es+10000)
                    mse=float(np.mean((forward(theta,stream.ez[r],mask)-stream.ey[r])**2))
                    rows.append({'lr':lr,'env_seed':es,'model':label,'task':r,'family':int(stream.family[r]),
                                 'baseline':baseline,'initial':initial,'final':mse,'ratio':mse/baseline,'clipped':nclip})
    eligible=[]
    for lr in PLAN['learning_rates']:
        rr=[r for r in rows if r['lr']==lr]
        if all(np.isfinite(r['final']) and r['ratio']<5 for r in rr) and sum(r['clipped'] for r in rr)<=.01*200*len(rr):eligible.append(lr)
    if not eligible:raise RuntimeError('No stable learning rate in declared grid')
    lr=min(eligible,key=lambda v:np.mean([r['ratio'] for r in rows if r['lr']==v]))
    selected=[r for r in rows if r['lr']==lr]
    learning={f'{kind}/{family}':float(np.mean([r['ratio'] for r in selected if r['model']==kind and r['family']==family]))
              for kind,*_ in kinds for family in (0,1)}
    gaps={}
    for fam in (0,1):
        per=[]
        for es in PLAN['environment_seeds']:
            tan=np.mean([r['ratio'] for r in selected if r['env_seed']==es and r['model']=='tanh16' and r['family']==fam])
            rel=np.mean([r['ratio'] for r in selected if r['env_seed']==es and r['model']=='relu16' and r['family']==fam])
            per.append(float(tan-rel))
        gaps[str(fam)]={'env_differences_tanh_minus_relu':per,'mean':float(np.mean(per))}
    interaction=abs(gaps['0']['mean']-gaps['1']['mean'])
    hetero=any(abs(g['mean'])>=.05 and sum(np.sign(d)==np.sign(g['mean']) for d in g['env_differences_tanh_minus_relu'])>=2 for g in gaps.values()) and interaction>=.05
    interference=[]
    for es in PLAN['environment_seeds']:
        stream=Stream(es,False,replace(Config(),eval_size=2048))
        a=int(np.flatnonzero(stream.family==0)[0]);b=int(np.flatnonzero(stream.family==1)[0])
        for arch in ('homogeneous','heterogeneous'):
            mask=activation_mask(arch,True);theta=initialize(3301,arch,True)
            theta,_=fit(theta,mask,stream,a,lr,es+20000)
            before=[float(np.mean((forward(theta,stream.ez[r],mask)-stream.ey[r])**2)) for r in (a,b)]
            theta,_=fit(theta,mask,stream,b,lr,es+30000)
            after=[float(np.mean((forward(theta,stream.ez[r],mask)-stream.ey[r])**2)) for r in (a,b)]
            interference.append({'env_seed':es,'architecture':arch,'tasks':[a,b],'before':before,'after':after,'old_task_increase':after[0]-before[0]})
    inter_ok=all(np.median([r['old_task_increase'] for r in interference if r['architecture']==arch])>=.05 and
                 sum(r['old_task_increase']>0 for r in interference if r['architecture']==arch)>=2 for arch in ('homogeneous','heterogeneous'))
    out={'plan':PLAN,'selected_lr':lr,'learning_ratios':learning,'capability_gaps':gaps,'family_interaction':interaction,
         'interference':interference,'learnability_pass':all(v<=.70 for v in learning.values()),
         'heterogeneity_pass':bool(hetero),'interference_pass':bool(inter_ok),'raw_single_task_results':rows,
         'cpu_seconds':time.process_time()-start}
    out['passed']=out['learnability_pass'] and out['heterogeneity_pass'] and out['interference_pass']
    (OUT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ('raw_single_task_results','plan')},indent=2))

if __name__=='__main__':main()
