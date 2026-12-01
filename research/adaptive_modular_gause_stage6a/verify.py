"""Independent geometry/artifact checks, no trajectory regeneration."""
import ast,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from .common import ROOT,REPO,PRIOR,sha,save
from .analyze import readcsv

def main():
    lock=json.loads((ROOT/'configs/source_lock.json').read_text())
    for p,h in lock['files'].items():assert sha(REPO/p)==h,p
    paths=sorted((ROOT/'results/offline').iterdir());assert len(paths)==96
    states=0;rows=0;checks=0;hashes=0;max_constraint_violation=0.;counts={}
    for pi,path in enumerate(paths):
        s=json.loads((path/'summary.json').read_text());assert s['committed_updates']==s['new_training_examples']==0
        assert sha(PRIOR/'results/reporting'/path.name/'checkpoints.npz')==s['source_checkpoint_sha256']
        for name,h in s['files'].items():assert sha(path/name)==h;hashes+=1
        rr=readcsv(path/'capabilities.csv.gz');rows+=len(rr);ss=readcsv(path/'states.csv.gz');assert len(ss)==119
        with np.load(path/'geometry.npz') as d:
            assert d['g'].shape==(119,224) and d['H'].shape==(119,4,224)
            for j in range(119):
                g=d['g'][j];keep=d['capabilities'][j]>=0;H=d['H'][j][keep];w=d['weights'][j][keep];v=d['gem'][j];a=d['agem'][j]
                m=w@H if len(H) else np.zeros(224);expected=g.copy()
                if m@m>0 and g@m<0:expected=g-(g@m)/(m@m)*m
                assert np.allclose(expected,a,rtol=1e-10,atol=1e-11)
                actual=a if s['identity']['rule']=='agem' else g
                actual=actual*min(1.,10/np.linalg.norm(actual)) if np.linalg.norm(actual)>0 else actual
                assert np.allclose(actual,d['actual'][j],rtol=0,atol=1e-11)
                norms=np.linalg.norm(H,axis=1);A=H[norms>0]/norms[norms>0,None];alpha=d['dual'][j][keep][norms>0]
                assert np.all(alpha>=-1e-9)
                if len(A):
                    violation=max(0.,-float(np.min(A@v)));max_constraint_violation=max(max_constraint_violation,violation)
                    assert violation<1e-8 and np.max(np.abs(alpha*(A@v)))<1e-8
                assert np.linalg.norm(v-g-A.T@alpha)<1e-8
                assert np.isclose(g@v,v@v,atol=1e-8)
                assert np.linalg.norm(v)<=np.linalg.norm(a)+1e-8
                # Fixed state index 500 in every fourth sorted run: 24 independent QP checks.
                if pi%4==0 and j==49:
                    constraints=[] if not len(A) else [{'type':'ineq','fun':lambda x:A@x,'jac':lambda x:A}]
                    ref=minimize(lambda x:.5*np.sum((x-g)**2),np.zeros(224),jac=lambda x:x-g,method='SLSQP',constraints=constraints,options={'ftol':1e-12,'maxiter':300})
                    assert ref.success and np.allclose(v,ref.x,atol=2e-7);checks+=1
                states+=1
        for row in rr:
            if row['sampled']:
                assert row['eligible'] and row['sample_count']>0 and row['sample_count']<=row['stored_count']<=7
                if row['history_norm']>0:
                    assert row['h_dot_gem']/row['history_norm']>=-1e-8
            assert row['sampled']==(row['sample_count']>0)
    assert states==11424 and checks==24
    # Rule out a step call or direct parameter mutation in the diagnostic entry point.
    tree=ast.parse((ROOT/'diagnose.py').read_text())
    assert not any(isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='step' for node in ast.walk(tree))
    assert not any(isinstance(node,ast.AugAssign) and 'theta' in ast.unparse(node.target) for node in ast.walk(tree))
    prior=json.loads((ROOT/'verification/prior_files.json').read_text())['files']
    for p,h in prior.items():
        source=ROOT/'archive/README-at-ca57925.md' if p=='README.md' else REPO/p
        assert sha(source)==h,p
    save(ROOT/'verification/checks.json',dict(passed=True,geometry_states=states,capability_rows=rows,independent_slsqp_states=checks,
        raw_file_hashes=hashes,prior_files_preserved=len(prior),maximum_normalized_constraint_violation=max_constraint_violation,
        no_step_calls=True,no_parameter_commit=True,new_training_updates=0,unit_tests=8))
    print(json.dumps(dict(states=states,capability_rows=rows,independent_qp_checks=checks,prior_files_preserved=len(prior),passed=True)))
if __name__=='__main__':main()
