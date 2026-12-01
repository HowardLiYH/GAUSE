"""Prospective sixteen-test family; exact integer retention guards."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
MATRIX=json.loads((ROOT.parent/'adaptive_modular_gause_stage9a/configs/matrix.json').read_text())

def primary(errors,counts):
    e=np.asarray(errors);n=np.asarray(counts)
    if e.shape!=(10,2,11) or n.shape!=e.shape or np.any(n<=0):raise ValueError('Empty/malformed primary cell')
    return float(np.mean(e/n))

def estimate(d):
    d=np.asarray(d,np.float64);assert len(d)==12 and np.isfinite(d).all()
    mean=float(d.mean());se=float(d.std(ddof=1)/np.sqrt(12))
    p=float(2*t.sf(abs(mean/se),11)) if se else (1. if mean==0 else 0.)
    margin=float(t.ppf(.975,11)*se);sim=float(t.ppf(1-.05/(2*16),11)*se)
    return dict(mean_pp=mean,se=se,p=p,lower=mean-margin,upper=mean+margin,
                simultaneous_lower=mean-sim,simultaneous_upper=mean+sim,improving_orders=int(np.count_nonzero(d<0)))

def holm(rows):
    last=0.
    for rank,i in enumerate(sorted(range(len(rows)),key=lambda j:rows[j]['p'])):
        last=max(last,min(1.,(len(rows)-rank)*rows[i]['p']));rows[i]['holm_p']=last

def endpoints(run):
    snapshots=run['snapshots'];by_episode={s['episode']:i for i,s in enumerate(snapshots)}
    out={}
    for b in range(1,11):
        for phase,index in [('before_return',by_episode[f'{b}b']-1),('final',len(snapshots)-1)]:
            assert index>=0
            row=next(r for r in snapshots[index]['buckets'] if r['context']==b-1);p=row['groups']['primary'];route=row['served_route']
            assert p['counts']==[50]*11
            out[f'{b}_{phase}']=sum(p['errors'][route])
    return out

def analyze(runs):
    data={(r['config'],r['order'],r['initialization']):r for r in runs};assert len(data)==len(runs)==408
    eps={key:endpoints(r) for key,r in data.items()};tests=[];guards=[];pairs=[]
    for comparison in MATRIX['primary_comparisons']:
        candidate=comparison['candidate'];reference=comparison['reference'];name=candidate+'_vs_'+reference;d=[];fails=0
        for order in range(811001,811013):
            cs=[data[candidate,order,i] for i in [819001,819002]];rs=[data[reference,order,i] for i in [819001,819002]]
            diff=100*(sum(primary(r['cell_errors'],r['cell_counts']) for r in cs)-sum(primary(r['cell_errors'],r['cell_counts']) for r in rs))/2
            d.append(diff);pairs.append(dict(comparison=name,order=order,difference_pp=diff))
            for endpoint in eps[candidate,order,819001]:
                numerator=sum(eps[candidate,order,i][endpoint]-eps[reference,order,i][endpoint] for i in [819001,819002])
                # Two initializations * 11 classes * 50 examples. A 2-point margin is exactly 22 errors.
                passed=numerator<=22;fails+=not passed
                guards.append(dict(comparison=name,order=order,endpoint=endpoint,error_count_difference=numerator,difference_pp=numerator/11,margin_pp=2,passed=passed))
        tests.append(dict(comparison=name,candidate=candidate,reference=reference,**estimate(d),failed_guards=fails))
    assert len(tests)==16 and len(guards)==3840;holm(tests)
    for r in tests:
        r['prediction_pass']=r['mean_pp']<=-2 and r['upper']<0 and r['holm_p']<.05 and r['improving_orders']>=8
        r['success']=r['prediction_pass'] and r['failed_guards']==0
    return dict(tests=tests,guards=guards,pairs=pairs)
