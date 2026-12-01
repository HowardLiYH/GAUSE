"""Post-analysis cross-check using scipy paired tests and independently selected endpoints."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import ttest_rel,t
ROOT=Path(__file__).resolve().parent

def main():
    output=json.loads((ROOT/'analysis/statistics.json').read_text())
    runs=[json.loads(p.read_text()) for p in (ROOT/'results/reporting').glob('*.json')]
    data={(r['config'],r['order'],r['initialization']):r for r in runs};assert len(data)==408
    pvalues=[];guard_count=0
    for row in output['tests']:
        cs=[];rs=[]
        for order in range(811001,811013):
            cv=[];rv=[]
            for init in [819001,819002]:
                for config,target in [(row['candidate'],cv),(row['reference'],rv)]:
                    r=data[config,order,init];e=np.array(r['cell_errors']);n=np.array(r['cell_counts'])
                    # Explicit nested averaging rather than flattening.
                    target.append(100*sum(sum(sum(e[b,h,c]/n[b,h,c] for c in range(11))/11 for h in range(2))/2 for b in range(10))/10)
            cs.append(sum(cv)/2);rs.append(sum(rv)/2)
            for bucket in range(1,11):
                for phase in ['before_return','final']:
                    endpoint=f'{bucket}_{phase}';sums=[]
                    for config in [row['candidate'],row['reference']]:
                        total=0
                        for init in [819001,819002]:
                            r=data[config,order,init];snapshots=r['snapshots']
                            j=len(snapshots)-1 if phase=='final' else next(i for i,s in enumerate(snapshots) if s['episode']==f'{bucket}b')-1
                            b=next(b for b in snapshots[j]['buckets'] if b['context']==bucket-1)
                            total+=sum(b['groups']['primary']['errors'][b['served_route']])
                        sums.append(total)
                    expected=sums[0]-sums[1]
                    g=next(g for g in output['guards'] if g['comparison']==row['comparison'] and g['order']==order and g['endpoint']==endpoint)
                    assert g['error_count_difference']==expected and g['passed']==(expected<=22)
                    guard_count+=1
        test=ttest_rel(cs,rs);ci=test.confidence_interval(.95);diff=np.array(cs)-rs
        assert abs(row['mean_pp']-diff.mean())<1e-12
        assert abs(row['p']-float(test.pvalue))<1e-10
        assert abs(row['lower']-float(ci.low))<1e-10 and abs(row['upper']-float(ci.high))<1e-10
        bound=t.ppf(1-.05/32,11)*diff.std(ddof=1)/np.sqrt(12)
        assert abs(row['simultaneous_upper']-(diff.mean()+bound))<1e-10
        pvalues.append(float(test.pvalue))
    order=np.argsort(pvalues,kind='stable');adjusted=np.minimum(1,np.maximum.accumulate(np.array(pvalues)[order]*(16-np.arange(16))))
    for i,adj in zip(order,adjusted):assert abs(output['tests'][i]['holm_p']-adj)<1e-9
    assert guard_count==3840
    result=dict(passed=True,independently_checked_tests=16,independently_checked_guards=3840,initializations_averaged_before_order_inference=True,ordinary_and_simultaneous_intervals_checked=True,exact_two_point_boundary_checked=True)
    (ROOT/'verification/statistics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
