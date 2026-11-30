"""Read-only supplementary descriptive tables; no fitted decisions or new runs."""
import csv,gzip,json
from collections import defaultdict
import numpy as np
from .runner import ROOT,write_json
from .state import Evidence
from .analyze_report import csv_write,ratio

def main():
    out=ROOT/'results/analysis';strata=list(csv.DictReader((out/'strata.csv').open()));table=list(csv.DictReader((out/'estimators_by_environment.csv').open()))
    grouped=defaultdict(lambda:defaultdict(float))
    for r in strata:
        if float(r['threshold'])!=.5:continue
        g=grouped[r['rule'],r['estimator'],r['stratum'],r['group']]
        for key in ('n','abs_error','bias','positive','false_positive','reference_adequate','true_positive'):g[key]+=float(r[key])
    csv_write(out/'strata_pooled.csv',[dict(rule=k[0],estimator=k[1],stratum=k[2],group=k[3],**v,
          mae=v['abs_error']/v['n'],signed_bias=v['bias']/v['n'],false_fraction=ratio(v['false_positive'],v['positive']),detection=ratio(v['true_positive'],v['reference_adequate'])) for k,v in sorted(grouped.items())])
    # Full confusion and status counts, including undefined/unobserved reference states.
    conf=defaultdict(int)
    for r in csv.DictReader((out/'confusion.csv').open()):conf[r['rule'],r['threshold'],r['estimator'],r['reference'],r['declaration']]+=int(r['count'])
    csv_write(out/'confusion_pooled.csv',[dict(rule=k[0],threshold=k[1],estimator=k[2],reference=k[3],declaration=k[4],count=v) for k,v in sorted(conf.items())])
    sensitivity=[]
    for rule in ('sgd','agem'):
        for th in (.25,.5,.75):
            for est in ('A_EMA','B_discovery','C_freshness','D_audit'):
                sel=[r for r in table if r['rule']==rule and float(r['threshold'])==th and r['estimator']==est]
                sums={k:sum(float(r[k] or 0) for r in sel) for k in ('positive','false_positive','true_positive','ref_adequate','negative','false_negative_declaration','eligible','definite')}
                sensitivity.append(dict(rule=rule,threshold=th,estimator=est,**sums,false_fraction=ratio(sums['false_positive'],sums['positive']),
                 detection=ratio(sums['true_positive'],sums['ref_adequate']),coverage=ratio(sums['definite'],sums['eligible'])))
    csv_write(out/'threshold_sensitivities.csv',sensitivity)
    audit=[];totals=defaultdict(int);maxrss=0;delay=[]
    for p in sorted((ROOT/'results/development').iterdir()):
        sm=json.loads((p/'summary.json').read_text());identity={k:sm[k] for k in ('environment','initialization','rule')}
        for k,v in sm['counts'].items():totals[k]+=v
        maxrss=max(maxrss,sm['peak_process_rss_bytes'])
        with np.load(p/'checkpoints.npz') as cp:e=Evidence(cp['evidence'][-1])
        for s in range(5):
            m=e.cap[s];queries=int(m['audit_queries']);completed=int(m['audit_block'])
            audit.append(dict(**identity,capability=s,completed_blocks=completed,consumed_blocks=queries,
              ready_unconsumed_end=e.audit_ready(s),last_consumed=int(m['consumed_time']),last_ready=int(m['ready_time']),
              completed_refill_wait_total=int(m['refresh_wait_total']),final_wait_censored=bool(m['consumed']),
              final_wait_age=1200-int(m['consumed_time']) if m['consumed'] else 0))
        # Only authorized observed schedule determines when audit refill can happen.
        rows=[json.loads(x) for x in gzip.open(p/'assessments.jsonl.gz','rt') if x.strip()]
        for r in rows:
            if r['expert']!=0 or not r['audit_queried']:continue
            t=r['t'];s=r['capability'];future=[]
            from .environment import SCHEDULE
            for u in range(t,1200):
                if SCHEDULE[u//100]==s:future.append(u+1)
                if len(future)==2:break
            delay.append(dict(**identity,capability=s,consumed_at=t,refresh_wait=(future[1]-t) if len(future)==2 else None,
              censored=len(future)<2,followup_until_end=1200-t))
    csv_write(out/'audit_turnover.csv',audit);csv_write(out/'audit_refresh_waits.csv',delay)
    # Independently recompute primary totals from raw rows (different loop structure).
    check=defaultdict(lambda:dict(eligible=0,positive=0,false_positive=0,true_positive=0,ref_adequate=0,definite=0))
    for p in sorted((ROOT/'results/development').iterdir()):
        sm=json.loads((p/'summary.json').read_text());rule=sm['rule']
        for line in gzip.open(p/'assessments.jsonl.gz','rt'):
            r=json.loads(line)
            if not r['eligible']:continue
            truth=r['reference_loss']<=.5*r['zero_reference']
            for est,status in zip(('A_EMA','B_discovery','C_freshness','D_audit'),r['statuses']['0.5']):
                g=check[rule,est];g['eligible']+=1;g['ref_adequate']+=truth;g['definite']+=status in ('adequate','inadequate')
                g['positive']+=status=='adequate';g['false_positive']+=(status=='adequate' and not truth);g['true_positive']+=(status=='adequate' and truth)
    for r in json.loads((out/'findings.json').read_text())['primary']:
        assert all(v==r[k] for k,v in check[r['rule'],r['estimator']].items())
    result=dict(primary_totals_recomputed=True,total_counters=dict(totals),max_trajectory_process_rss_bytes=maxrss,
       completed_audit_blocks=sum(r['completed_blocks'] for r in audit),joint_audit_consumptions=sum(r['consumed_blocks'] for r in audit),
       observed_refill_waits=sum(not r['censored'] for r in delay),censored_refill_waits=sum(r['censored'] for r in delay),
       refill_wait_min=min(r['refresh_wait'] for r in delay if not r['censored']),refill_wait_max=max(r['refresh_wait'] for r in delay if not r['censored']),
       refill_wait_median=float(np.median([r['refresh_wait'] for r in delay if not r['censored']])))
    write_json(out/'supplement.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
