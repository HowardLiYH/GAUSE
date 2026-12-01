"""Full preserved baseline parity, actual GEM checks, continuation and resource gate."""
import json
import time
import numpy as np
from scipy.optimize import minimize
from research.adaptive_modular_gause_stage5a import runner as original
from research.adaptive_modular_gause_stage5a.environment import Environment,SCHEDULE
from research.adaptive_modular_gause_stage5a.observers import assess,cached_diagnostics
from research.adaptive_modular_gause_stage5c.metrics import summarize
from research.adaptive_modular_gause_stage6a.projection_diagnostic import normalized
from .common import ROOT,save,jsonlines
from .learner import learning_class


def equal(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,np.ndarray):return np.array_equal(a,b,equal_nan=True)
    return a==b


def resume(path):
    identity=json.loads((path/'summary.json').read_text())['identity'];env=Environment(identity['environment'])
    with np.load(path/'checkpoints.npz') as cp:
        start={k:np.array(cp[k][49],copy=True) for k in cp.files};expected={k:np.array(cp[k][59],copy=True) for k in cp.files}
    obj=learning_class(identity['policy']).restore(identity['initialization'],identity['rule'],start)
    probes=env.probes(2048);unknown=env.unknown_probes(2048);original.boundary(obj,probes,unknown,4,'after')
    recorded=list(jsonlines(path/'trace.jsonl.gz'))
    for t in range(500,600):
        if t%100==0:
            obj.observe(SCHEDULE[t//100]);original.boundary(obj,probes,unknown,t//100,'before')
        assert obj.step(*env.packet(t))==recorded[t]
        if (t+1)%10==5:cached_diagnostics(obj)
        if (t+1)%10==0:assess(obj);original.reference(obj,probes)
    assert equal(obj.snapshot(),expected)


def numerical(path):
    identity=json.loads((path/'summary.json').read_text())['identity'];checks=0
    with np.load(path/'protection_geometry.npz') as data:
        for j in range(120):
            g=data['g'][j];H=data['H'][j][data['capabilities'][j]>=0];v=data['raw'][j]
            if identity['rule']!='gem':continue
            A,_,keep=normalized(H);alpha=data['dual'][j][:len(H)][keep]
            assert np.all(alpha>=-1e-8) and np.linalg.norm(v-g-A.T@alpha)<1e-8
            if len(A):assert min(A@v)>=-1e-8 and max(abs(alpha*(A@v)))<1e-8
            assert np.isclose(g@v,v@v,atol=1e-8)
            if j in (10,49,59,89,119):
                constraints=[] if not len(A) else [dict(type='ineq',fun=lambda x:A@x,jac=lambda x:A)]
                ref=minimize(lambda x:.5*np.sum((x-g)**2),np.zeros(224),jac=lambda x:x-g,method='SLSQP',constraints=constraints,options=dict(ftol=1e-12,maxiter=300))
                assert ref.success and np.allclose(v,ref.x,atol=2e-7,rtol=0);checks+=1
    return checks


def main():
    paths=sorted((ROOT/'results/preflight').iterdir());assert len(paths)==6
    summaries=[];parity=[];solvers=0;prefixes=[]
    for path in paths:
        summary=json.loads((path/'summary.json').read_text());summaries.append(summary);identity=summary['identity']
        assert identity['environment']==51001 and identity['initialization']==51008
        summarize(path);resume(path);solvers+=numerical(path)
        assert summary['resources']['assignment_calls']==1100
        assert summary['resources']['map_cost_evaluations']==1100*{'balanced':6,'nonempty':14}[identity['policy']]
        with np.load(path/'checkpoints.npz') as cp:prefixes.append({k:cp[k][:10].copy() for k in cp.files})
        if identity['rule']=='gem':continue
        reference=ROOT.parent/'adaptive_modular_gause_stage5c/results/preflight'/path.name
        with np.load(path/'checkpoints.npz') as a,np.load(reference/'checkpoints.npz') as b:
            assert a.files==b.files and all(np.array_equal(a[k],b[k],equal_nan=True) for k in a.files)
        for name in ('trace.jsonl.gz','assessments.jsonl.gz','cached_ledger.jsonl.gz'):
            got=list(jsonlines(path/name));expected=list(jsonlines(reference/name))
            if name=='trace.jsonl.gz':got=[{k:v for k,v in r.items() if k!='solver'} for r in got]
            assert got==expected,name
        assert json.loads((path/'boundaries.json').read_text())==json.loads((reference/'boundaries.json').read_text())
        import gzip
        with gzip.open(path/'curves.json.gz','rt') as a,gzip.open(reference/'curves.json.gz','rt') as b:assert json.load(a)==json.load(b)
        parity.append(dict(**identity,exact=True))
    assert all(equal(prefixes[0],p) for p in prefixes[1:])
    ledger=[json.loads(line) for line in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    charged=sum(r['charged_cpu_seconds'] for r in ledger);costs=[r['cpu_seconds'] for r in summaries]
    projected=charged+2*144*max(costs)+1200
    passed=projected<7200
    save(ROOT/'verification/preflight.json',dict(full_baseline_parity=parity,checkpoint_continuations=6,
        continuation_updates=600,exact_six_arm_prefix=True,independent_qp_solutions=solvers,
        preflight_trajectories=6,preflight_training_updates=7200,cpu_per_run=costs,
        charged_before_gate_completion=charged,reporting_projection=2*144*max(costs),analysis_verification_reserve=1200,
        projected_total_cpu=projected,cpu_ceiling=7200,reporting_authorized_by_checks=passed,verified_unix=time.time()))
    assert passed,'Full experiment exceeds CPU ceiling'
    print(json.dumps(dict(parity=len(parity),continuations=6,independent_qp_solutions=solvers,projected_cpu=projected,gate='PASS')),flush=True)


if __name__=='__main__':main()
