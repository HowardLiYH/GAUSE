"""Approved eighteen-test family and twenty guards; environment-level paired inference."""
import numpy as np
from scipy.stats import t as student
from research.adaptive_modular_gause_stage5c.metrics import CAL_GUARDS
from .common import CFG
CONTRASTS=tuple(tuple(x) for x in CFG['contrasts'])

def estimate(values,ni=False):
    x=np.asarray(values,float);assert len(x)==12 and np.isfinite(x).all()
    constant=bool(np.all(x==x[0]));center=float(x[0]) if constant else float(x.mean())
    se=0. if constant else float(x.std(ddof=1)/np.sqrt(len(x)))
    if ni:
        p=float(student.cdf((center-.05)/se,11)) if se else (0. if center<.05 else 1.)
        return dict(mean=center,se=se,p=p,upper_one_sided=center+student.ppf(.95,11)*se,
                    simultaneous_upper_one_sided=center+student.ppf(1-.05/18,11)*se,margin=.05)
    p=float(2*student.sf(abs(center/se),11)) if se else (1. if center==0 else 0.)
    d=float(student.ppf(.975,11)*se);sd=float(student.ppf(1-.05/36,11)*se)
    return dict(mean=center,se=se,p=p,lower=center-d,upper=center+d,simultaneous_lower=center-sd,
                simultaneous_upper=center+sd,improving_environments=int(np.sum(x<0)))

def adjust(rows):
    previous=0.
    for rank,index in enumerate(sorted(range(len(rows)),key=lambda i:rows[i]['p'])):
        previous=max(previous,min(1.,(len(rows)-rank)*rows[index]['p']));rows[index]['holm_p']=previous

def evaluate(envrows):
    data={(r['architecture'],r['rule'],r['environment']):r for r in envrows}
    environments=sorted({r['environment'] for r in envrows});assert len(environments)==12 and len(data)==144
    tests=[];pairs=[];guards=[];comparisons=[]
    for rule in CFG['rules']:
        for candidate,reference in CONTRASTS:
            name=f'{candidate}_vs_{reference}_{rule}';local=[]
            for env in environments:
                a=data[candidate,rule,env];b=data[reference,rule,env];failures=[]
                for endpoint in CAL_GUARDS:
                    change=a[endpoint]-b[endpoint];tol=max(.01,.1*b[endpoint]);passed=change<=tol
                    guards.append(dict(comparison=name,environment=env,endpoint=endpoint,candidate_loss=a[endpoint],reference_loss=b[endpoint],difference=change,tolerance=tol,passed=bool(passed)))
                    if not passed:failures.append(endpoint)
                row=dict(comparison=name,environment=env,retention_pass=not failures,failed_guards=len(failures))
                for metric in ('mse_primary','A1_before_return','A1_before_return_best'):
                    assert np.isfinite(a[metric]) and np.isfinite(b[metric]) and b[metric]>0
                    row[metric+'_relative']=(a[metric]-b[metric])/b[metric]
                    row[metric+'_absolute']=a[metric]-b[metric]
                row['candidate_mse']=a['mse_primary'];row['reference_mse']=b['mse_primary'];local.append(row);pairs.append(row)
            tests.append(dict(comparison=name,endpoint='mse_primary',kind='reduction',**estimate([r['mse_primary_relative'] for r in local])))
            if (candidate,reference)==('D','E'):
                for endpoint in ('A1_before_return','A1_before_return_best'):
                    tests.append(dict(comparison=name,endpoint=endpoint,kind='reduction',**estimate([r[endpoint+'_relative'] for r in local])))
                tests.append(dict(comparison=name,endpoint='mse_primary',kind='noninferiority',**estimate([r['mse_primary_relative'] for r in local],True)))
            absolute=estimate([r['mse_primary_absolute'] for r in local])
            comparisons.append(dict(comparison=name,candidate=candidate,reference=reference,rule=rule,
              candidate_mse=float(np.mean([r['candidate_mse'] for r in local])),reference_mse=float(np.mean([r['reference_mse'] for r in local])),
              absolute_difference=absolute['mean'],absolute_lower=absolute['lower'],absolute_upper=absolute['upper'],
              retention_failed_environments=sum(not r['retention_pass'] for r in local),retention_failed_endpoints=sum(r['failed_guards'] for r in local)))
    assert len(tests)==18 and len(guards)==2880
    adjust(tests)
    for row in tests:
        if row['kind']=='reduction':row['benefit_pass']=bool(row['mean']<=-.1 and row['upper']<0 and row['holm_p']<.05 and row['improving_environments']>=8)
        else:row['noninferiority_pass']=bool(row['upper_one_sided']<.05 and row['holm_p']<.05)
    for row in comparisons:
        subset=[t for t in tests if t['comparison']==row['comparison']]
        pred=next(t for t in subset if t['endpoint']=='mse_primary' and t['kind']=='reduction')
        row['prediction_benefit_pass']=pred['benefit_pass'];row['all_retention_guards_pass']=row['retention_failed_environments']==0
        row['prediction_led_success']=row['prediction_benefit_pass'] and row['all_retention_guards_pass']
        row['retention_led_success']=None
        if (row['candidate'],row['reference'])==('D','E'):
            endpoints=[t for t in subset if t['endpoint'].startswith('A1_')]
            ni=next(t for t in subset if t['kind']=='noninferiority')
            row['retention_led_success']=all(t['benefit_pass'] for t in endpoints) and ni['noninferiority_pass'] and row['all_retention_guards_pass']
    return dict(tests=tests,comparisons=comparisons,pairs=pairs,guards=guards)

def metrics(trace,curves):
    mse=np.array([r['served_loss'] for r in trace]);best=np.array([min(r['training_losses']) for r in trace])
    out=dict(mse_primary=float(mse[100:].mean()),mse_total=float(mse.mean()),population_best_minibatch=float(best[100:].mean()),
             minibatch_serving_gap=float((mse-best)[100:].mean()))
    table={(r['visit'],r['updates']):r for r in curves};assert len(table)==72
    def val(v,u,s,kind):return float(np.mean(np.asarray(table[v,u][kind])[s]))
    for suffix,kind in (('','served'),('_best','best')):
        out['A0_after_B'+suffix]=val(1,100,0,kind);out['A0_after_A1'+suffix]=val(4,100,0,kind)
        out['BCD_after_A1'+suffix]=val(4,100,[1,2,3],kind)
        out['A0_before_return1'+suffix]=val(6,0,0,kind);out['A0_before_return2'+suffix]=val(10,0,0,kind)
        out['A1_before_return'+suffix]=val(9,0,4,kind)
        out['BCD_before_returns'+suffix]=float(np.mean([val(v,0,s,kind) for v,s in ((5,1),(7,2),(8,3),(11,1))]))
        out['final_A0'+suffix]=val(11,100,0,kind);out['final_A1'+suffix]=val(11,100,4,kind);out['final_BCD'+suffix]=val(11,100,[1,2,3],kind)
        out['A0_first_acquired'+suffix]=val(0,100,0,kind);out['A1_first_acquired'+suffix]=val(4,100,4,kind)
        for s,label,v in [(1,'B',1),(2,'C',2),(3,'D',3)]:
            out[label+'_first_acquired'+suffix]=val(v,100,s,kind);out['final_'+label+suffix]=val(11,100,s,kind)
        out['A1_forgetting'+suffix]=out['A1_before_return'+suffix]-out['A1_first_acquired'+suffix]
    return out
