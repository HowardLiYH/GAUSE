"""Approved ten-test family; independent environments are the inference units."""
import numpy as np
from scipy.stats import t as student
from research.adaptive_modular_gause_stage5c.metrics import CAL_GUARDS

CONTRASTS=(
    ('nonempty_gem_vs_nonempty_agem',('nonempty','gem'),('nonempty','agem')),
    ('balanced_gem_vs_balanced_agem',('balanced','gem'),('balanced','agem')),
    ('nonempty_gem_vs_balanced_gem',('nonempty','gem'),('balanced','gem')),
    ('nonempty_gem_vs_balanced_agem',('nonempty','gem'),('balanced','agem')))


def estimate(values,noninferiority=False):
    x=np.array(values,float);n=len(x);assert n>=2 and np.isfinite(x).all()
    constant=bool(np.all(x==x[0]))
    center=float(x[0]) if constant else float(x.mean())
    se=0. if constant else float(x.std(ddof=1)/np.sqrt(n));df=n-1
    if noninferiority:
        p=float(student.cdf((center-.05)/se,df)) if se else (0. if center<.05 else 1.)
        return dict(mean=center,se=se,n=n,p=p,upper_one_sided=center+float(student.ppf(.95,df))*se,
            simultaneous_upper_one_sided=center+float(student.ppf(.995,df))*se,margin=.05)
    p=float(2*student.sf(abs(center/se),df)) if se else (1. if center==0 else 0.)
    d=float(student.ppf(.975,df))*se;sd=float(student.ppf(.9975,df))*se
    return dict(mean=center,se=se,n=n,p=p,lower=center-d,upper=center+d,
        simultaneous_lower=center-sd,simultaneous_upper=center+sd,improving_environments=int(np.sum(x<0)))


def adjust(rows):
    prior=0.
    for rank,index in enumerate(sorted(range(len(rows)),key=lambda i:rows[i]['p'])):
        prior=max(prior,min(1.,(len(rows)-rank)*rows[index]['p']));rows[index]['holm_p']=prior


def evaluate(envrows):
    data={(r['policy'],r['rule'],r['environment']):r for r in envrows}
    environments=sorted({r['environment'] for r in envrows});assert len(environments)==12
    tests=[];pairs=[];guards=[];comparisons=[]
    for name,candidate,reference in CONTRASTS:
        local=[]
        for env in environments:
            a=data[*candidate,env];b=data[*reference,env];failures=[]
            for endpoint in CAL_GUARDS:
                change=a[endpoint]-b[endpoint];tol=max(.01,.1*b[endpoint]);passed=change<=tol
                guards.append(dict(comparison=name,environment=env,endpoint=endpoint,candidate_loss=a[endpoint],reference_loss=b[endpoint],difference=change,tolerance=tol,passed=bool(passed)))
                if not passed:failures.append(endpoint)
            row=dict(comparison=name,environment=env,candidate_mse=a['mse_primary'],reference_mse=b['mse_primary'],
                prediction_relative=(a['mse_primary']-b['mse_primary'])/b['mse_primary'],
                prediction_absolute=a['mse_primary']-b['mse_primary'],retention_pass=not failures,failed_guards=len(failures))
            for metric in ('A1_before_return','A1_before_return_best'):
                assert b[metric]>0
                row[metric+'_relative']=(a[metric]-b[metric])/b[metric]
                row[metric+'_absolute']=a[metric]-b[metric]
            pairs.append(row);local.append(row)
        tests.append(dict(comparison=name,endpoint='mse_primary',kind='reduction',**estimate([r['prediction_relative'] for r in local])))
        if name in (CONTRASTS[0][0],CONTRASTS[1][0]):
            for endpoint in ('A1_before_return','A1_before_return_best'):
                tests.append(dict(comparison=name,endpoint=endpoint,kind='reduction',**estimate([r[endpoint+'_relative'] for r in local])))
            tests.append(dict(comparison=name,endpoint='mse_primary',kind='noninferiority',**estimate([r['prediction_relative'] for r in local],True)))
        absolute=estimate([r['prediction_absolute'] for r in local])
        comparisons.append(dict(comparison=name,candidate='/'.join(candidate),reference='/'.join(reference),
            candidate_mse=float(np.mean([r['candidate_mse'] for r in local])),reference_mse=float(np.mean([r['reference_mse'] for r in local])),
            absolute_difference=absolute['mean'],absolute_lower=absolute['lower'],absolute_upper=absolute['upper'],
            retention_failed_environments=sum(not r['retention_pass'] for r in local),retention_failed_endpoints=sum(r['failed_guards'] for r in local)))
    assert len(tests)==10 and len(guards)==960
    adjust(tests)
    for row in tests:
        if row['kind']=='reduction':
            row['benefit_pass']=bool(row['mean']<=-.1 and row['upper']<0 and row['holm_p']<.05 and row['improving_environments']>=8)
        else:row['noninferiority_pass']=bool(row['upper_one_sided']<.05 and row['holm_p']<.05)
    for row in comparisons:
        name=row['comparison'];direct=name in (CONTRASTS[0][0],CONTRASTS[1][0])
        matching=[t for t in tests if t['comparison']==name]
        pred=next(t for t in matching if t['endpoint']=='mse_primary' and t['kind']=='reduction')
        row['prediction_benefit_pass']=pred['benefit_pass'];row['all_retention_guards_pass']=row['retention_failed_environments']==0
        row['joint_prediction_retention_success']=row['prediction_benefit_pass'] and row['all_retention_guards_pass']
        row['retention_led_protection_repair']=None
        if direct:
            a1=[t for t in matching if t['endpoint'].startswith('A1_')]
            ni=next(t for t in matching if t['kind']=='noninferiority')
            row['retention_led_protection_repair']=all(t['benefit_pass'] for t in a1) and ni['noninferiority_pass'] and row['all_retention_guards_pass']
    return tests,comparisons,pairs,guards
