"""Independent offline verification; never constructs or updates a learner."""
import ast,csv,gzip,json,time
from collections import defaultdict
import numpy as np
from .scan import ROOT,REPO,sha,save,check_lock

def main():
    lock=check_lock();start=json.loads((ROOT/'results/analysis_start.json').read_text())
    assert lock['created_unix']<start['started_unix'] and start['lock_sha256']==sha(ROOT/'configs/analysis_lock.json')
    prior=json.loads((ROOT/'verification/prior_files.json').read_text())['files']
    assert all(sha(REPO/p)==h for p,h in prior.items() if p!='README.md')
    assert sha(ROOT/'archive/README-at-27d5380.md')==prior['README.md']
    # Avoid calling candidate, map optimizer or summary implementation for numerical checks.
    cap={};summaries=defaultdict(lambda:np.zeros(4));candidate_rows=0;map_rows=0;bound_checks=0
    for r in map(json.loads,gzip.open(ROOT/'results/raw/competence.jsonl.gz','rt')):
        key=(r['environment'],r['initialization'],r['rule'],r['t'],r['capability']);cap[key]=r
        a=np.array(r['candidates'][0]['losses']);b=np.array(r['candidates'][1]['losses'])
        expected=[a,b,a if r['active'] else b,a if r['active'] else (a+b)/2]
        reference=np.array(r['reference_losses']);delta=reference[0]-reference[1]
        for k,x in enumerate(r['candidates']):
            value=np.array(x['losses']);assert np.allclose(value,expected[k],rtol=0,atol=1e-14)
            assert abs(x['delta']-(value[0]-value[1]))<1e-12
            assert abs(x['selection_regret']-(reference[x['selected']]-min(reference)))<1e-12
            assert abs(x['gap_abs_error']-abs(x['delta']-delta))<1e-12
            if r['eligible']:
                v=summaries[(r['environment'],r['initialization'],r['rule'],x['estimator'])]
                v+=np.array([1.,np.abs(value-reference).mean(),abs(x['delta']-delta),x['selection_regret']])
            candidate_rows+=1
    checks=0
    for r in map(json.loads,gzip.open(ROOT/'results/raw/matching.jsonl.gz','rt')):
        identity=(r['environment'],r['initialization'],r['rule'],r['t']);parent_rows=[cap[identity+(s,)] for s in r['pointers']]
        patterns=[[0,0,1,1],[0,1,0,1],[0,1,1,0],[1,0,0,1],[1,0,1,0],[1,1,0,0]]
        old=r['incumbent'];ref=[]
        for m in patterns:ref.append(sum(parent_rows[p]['reference_losses'][m[p]] for p in range(4))/4+.1*sum(x!=y for x,y in zip(m,old))/4)
        assert np.allclose(ref,r['reference_costs'],rtol=0,atol=1e-12)
        for k,x in enumerate(r['candidates']):
            values=[]
            for m in patterns:values.append(sum(parent_rows[p]['candidates'][k]['losses'][m[p]] for p in range(4))/4+.1*sum(x!=y for x,y in zip(m,old))/4)
            assert np.allclose(values,x['estimated_costs'],rtol=0,atol=1e-12)
            selected=x['selected_map_index'];assert values[selected]<=min(values)+1e-12
            assert abs(x['assignment_regret']-(ref[selected]-min(ref)))<1e-12
            # Gap-error bound for the identical current reference objective.
            upper=sum(pr['candidates'][k]['gap_abs_error'] for pr in parent_rows)/4
            assert x['assignment_regret']<=upper+1e-12
            bound_checks+=1;map_rows+=1
        checks+=1
    with (ROOT/'results/tables/competence_by_run.csv').open() as f:
        for r in csv.DictReader(f):
            v=summaries[(int(r['environment']),int(r['initialization']),r['rule'],r['estimator'])]
            assert v[0]==float(r['n'])
            for key,j in [('absolute_error_mean',1),('gap_abs_error_mean',2),('selection_regret_mean',3)]:assert abs(v[j]/v[0]-float(r[key]))<1e-12
    forbidden={'step','simulate','gradient','initialize','restore','consume','packet','batch'}
    for file in ('core.py','scan.py','summarize.py','verify.py'):
        for n in ast.walk(ast.parse((ROOT/file).read_text())):
            if isinstance(n,ast.Call):
                name=n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id if isinstance(n.func,ast.Name) else ''
                assert name not in forbidden,(file,name)
    scan=json.loads((ROOT/'results/scan_checks.json').read_text());assert scan['counters']['new_updates']==scan['counters']['new_samples']==scan['counters']['audit_reads']==0
    result=dict(passed=True,preserved_prior_files=len(prior),source_lock_files=len(lock['files']),prospective_lock=True,
       raw_capability_states=len(cap),candidate_rows_recomputed=candidate_rows,map_states_recomputed=checks,
       candidate_map_rows_recomputed=map_rows,gap_regret_bounds_checked=bound_checks,run_summaries_recomputed=len(summaries),
       new_training_updates=0,new_sample_identities=0,audit_evidence_reads=0,completed_unix=time.time())
    save(ROOT/'verification/checks.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
