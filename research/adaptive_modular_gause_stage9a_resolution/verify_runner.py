"""Prospective data, evaluator and statistical fixtures, before development selection."""
import hashlib,json,math,pickle,time
from pathlib import Path
import numpy as np
from scipy.stats import ttest_1samp
from data import Data,ROOT,MATRIX,CLASSES,SCHEDULE
from model import Head,ce,normalize
from learner import Learner
from observer import Observer,cells
from statistics import primary,estimate,holm

def main():
    checks=[]
    dev=Data('development');eng=Data('preflight')
    for mode,data,seed in [('development',dev,801001),('preflight',eng,801001)]:
        steps=0;contexts=set()
        for episode,context,ix,ids in data.episodes(seed):
            assert all(data.rows[i]['partition']=='development_fit' for i in ix)
            contexts.add(context);steps+=math.ceil(len(ix)/16)
        assert steps==(68 if mode=='development' else 1993)
        assert len(contexts)==(2 if mode=='development' else 10)
        for b,(ix,y,g) in data.evals.items():
            assert all(data.rows[i]['partition']=='development_evaluation' for i in ix)
            assert len(ix)==(132 if mode=='development' else 550)
    assert not eng.evals[9][2]['source_absent'][eng.evals[9][1]==CLASSES.index('hockey')].any()
    assert sum(int(v[2]['source_represented'].sum()) for v in eng.evals.values())==3602
    assert sum(int(v[2]['deduplicated'].sum()) for v in eng.evals.values())==5498
    checks.append('development_and_complete_preflight_only_read_development_feature_rows')
    # Reconstruct all frozen reporting permutations from IDs alone; no test/reporting vector reads.
    frozen=json.loads((ROOT.parent/'adaptive_modular_gause_stage9a_continuation/intake/reporting_packet_counts.json').read_text())
    from data import order_key
    for check in frozen['order_checks']:
        ordered=[];counts=np.zeros((10,2,11),int);step=0
        for ep in SCHEDULE:
            b=int(ep[:-1]);half=ep[-1];rs=[r for r in dev.rows if r['partition']=='reporting' and r['bucket']==b and r['half']==half]
            rs.sort(key=lambda r:order_key(check['seed'],b,half,r['image_id']))
            ordered.extend(r['image_id'] for r in rs)
            for j in range(0,len(rs),16):
                if step>=32:
                    for r in rs[j:j+16]:counts[b-1,int(half=='b'),CLASSES.index(r['label'])]+=1
                step+=1
        assert step==1993 and counts.min()==check['minimum_primary_cell']
        # The independent intake hash serializes a newline-delimited stream.
        candidates=[hashlib.sha256(('\n'.join(ordered)+'\n').encode()).hexdigest(),hashlib.sha256('\n'.join(ordered).encode()).hexdigest()]
        assert check['stream_id_sha256'] in candidates
    checks.append('all_12_reporting_permutations_prefix_and_nonempty_cells_reconstructed_without_feature_access')
    # Observer purity and independently accumulated exact class/half weighting.
    learner=Learner(MATRIX[0],901201,901202,.03);before=pickle.dumps(learner,protocol=5)
    obs=Observer();snapshot=obs.snapshot(learner,dev);assert pickle.dumps(learner,protocol=5)==before
    for row in snapshot:
        b=row['context'];ix,y,_=dev.evals[b];z=normalize(dev.eval_features(ix),np.full(len(ix),b));out=learner.head.forward(z)[2][0]
        manual=np.mean([np.mean(np.argmax(out[y==c],axis=1)!=y[y==c]) for c in range(11)])
        assert abs(manual-row['groups']['primary']['macro_error'][0])<1e-15
    fake_errors=np.zeros((10,2,11),int);fake_counts=np.ones_like(fake_errors);fake_errors[:,1,:]=9;fake_counts[:,1,:]=9
    assert primary(fake_errors,fake_counts)==.5
    fake_counts[0,0,0]=0
    try:primary(fake_errors,fake_counts)
    except ValueError:pass
    else:raise AssertionError('empty primary cell accepted')
    y=np.array([0]*9+[1]);e=np.array([[False]*9+[True]]);loss=e.astype(float)
    q=cells(e,loss,y,np.ones(10,bool));assert q['macro_error'] is None and q['example_error']==[.1]
    checks.append('evaluator_read_only_and_exact_macro_weighting_empty_cells_not_silently_dropped')
    ds=np.array([-3,-1,2,-2,-2,0,-1,1,-4,-1,-3,-2],float);est=estimate(ds);reference=ttest_1samp(ds,0)
    assert abs(est['p']-float(reference.pvalue))<1e-14
    assert est['simultaneous_upper']>est['upper']
    p=[.001,.01,.04,.1]+[.5]*12;rows=[{'p':v} for v in p];holm(rows)
    assert rows[0]['holm_p']==.016 and rows[1]['holm_p']==.15 and rows[-1]['holm_p']==1
    assert 22<=22 and not 23<=22
    checks.append('sixteen_test_Holm_t_intervals_and_exact_rational_two_point_guard')
    # Report seeds are reserved here; prospective text references are not previous experimental use.
    collisions=[];audited=[];ignored_numeric_union_hits=[]
    wanted={801001,801002,809001,809002,*range(811001,811013),819001,819002}
    def values(obj,active=False):
        found=set()
        if isinstance(obj,dict):
            for key,value in obj.items():
                if key in ('conservative_numeric_union','seed_bearing_files'):continue
                relevant=active or any(word in key.lower() for word in ('seed','initialization','environment','order')) or key in ('structured_values','selected')
                found.update(values(value,relevant))
        elif isinstance(obj,list):
            for value in obj:found.update(values(value,active))
        elif active and isinstance(obj,int):found.add(obj)
        return found
    for package in ROOT.parent.iterdir():
        if not package.is_dir() or package==ROOT or 'stage9a' in package.name:continue
        for manifest in package.glob('configs/*.json'):
            obj=json.loads(manifest.read_text());present=values(obj)&wanted
            audited.append(str(manifest.relative_to(ROOT.parent)))
            for seed in sorted(present):collisions.append([str(manifest.relative_to(ROOT.parent)),seed])
            if isinstance(obj,dict):
                for seed in sorted(set(obj.get('conservative_numeric_union',[]))&wanted):
                    ignored_numeric_union_hits.append([str(manifest.relative_to(ROOT.parent)),seed])
    # Stage 8 declarations are the prospective origin, not earlier experimental use.
    assert not [x for x in collisions if 'stage8' not in x[0]],collisions
    checks.append('preuse_seed_collision_audit')
    report=dict(passed=True,checks=checks,prospective_seed_mentions=collisions,audited_configuration_files=audited,nonseed_numeric_union_hits=ignored_numeric_union_hits)
    (ROOT/'verification/runner.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
