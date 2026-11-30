"""Full preserved baseline parity, resumed checkpoints and prospective CPU gate."""
import copy,json,time
from types import FunctionType
import numpy as np
from research.assignment_followup.core import load_checkpoint
from research.adaptive_modular_gause.core import engine as old
from research.adaptive_modular_gause_stage5a import runner as cr
from research.adaptive_modular_gause_stage5a.environment import Environment,SCHEDULE
from research.adaptive_modular_gause_stage5a.observers import assess,cached_diagnostics
from .adapters import original_simulator,calibration_class
from .common import ROOT,save,jsonlines
from .metrics import summarize
from .tests.test_mechanism import equal

def original_resume(path):
    result=json.loads((path/'summary.json').read_text());i=result['identity']
    final,tr,events,_=load_checkpoint(path/'checkpoint.npz')
    with np.load(path/'visit_states.npz') as cp:
        state={k:np.array(cp[k][4],copy=True) for k in cp.files};state['t']=int(state['t'])
        expected={k:np.array(cp[k][5],copy=True) for k in cp.files};expected['t']=int(expected['t'])
    prefix={k:np.concatenate((v[:500],np.zeros_like(v[500:]))) for k,v in tr.items()}
    # Empty unused sample slots are historically -1, not zero.
    for k in ('sample_ids','sample_tasks'):prefix[k][500:]=-1
    earlier=[e for e in events if e['block']<5]
    stream=old.n.Stream(i['environment'],i['condition']=='changed',old.CFG)
    state2,tr2,ev2=original_simulator(i['policy'])(stream,'matching',i['rule'],i['initialization'],start=(state,prefix,earlier),stop_at=600)
    assert equal(state2,expected)
    assert equal({k:v[:600] for k,v in tr2.items()},{k:v[:600] for k,v in tr.items()})
    assert equal(ev2,[e for e in events if e['block']<6])

def calibration_resume(path):
    i=json.loads((path/'summary.json').read_text())['identity'];env=Environment(i['environment'])
    with np.load(path/'checkpoints.npz') as cp:
        start={k:np.array(cp[k][49],copy=True) for k in cp.files};expected={k:np.array(cp[k][59],copy=True) for k in cp.files}
    obj=calibration_class(i['policy']).restore(i['initialization'],i['rule'],start)
    probes=env.probes(2048);unknown=env.unknown_probes(2048)
    # Historical snapshots precede the end-of-visit boundary evaluation.
    cr.boundary(obj,probes,unknown,4,'after')
    recorded=list(jsonlines(path/'trace.jsonl.gz'))
    for t in range(500,600):
        if t%100==0:
            obj.observe(SCHEDULE[t//100]);cr.boundary(obj,probes,unknown,t//100,'before')
        rec=obj.step(*env.packet(t));assert rec==recorded[t]
        if (t+1)%10==5:cached_diagnostics(obj)
        if (t+1)%10==0:assess(obj);cr.reference(obj,probes)
    assert equal(obj.snapshot(),expected)

def main():
    root=ROOT/'results/preflight';paths=sorted(p for p in root.iterdir() if p.is_dir());assert len(paths)==18
    summaries=[json.loads((p/'summary.json').read_text()) for p in paths];parity=[]
    for p,s in zip(paths,summaries):
        # Exercise every planned diagnostic before locking the reporting analysis.
        summarize(p)
        i=s['identity'];assert s['resources']['assignment_calls']==s['commits']-100
        assert s['resources']['map_cost_evaluations']==s['resources']['assignment_calls']*{'balanced':6,'nonempty':14,'unrestricted':16}[i['policy']]
        if i['family']=='original':original_resume(p)
        else:calibration_resume(p)
        if i['policy']!='balanced':continue
        if i['family']=='original':
            stream=old.n.Stream(i['environment'],i['condition']=='changed',old.CFG)
            expected=old.simulate(stream,'matching',i['rule'],i['initialization'])
            got=load_checkpoint(p/'checkpoint.npz')[:3];assert equal(got,expected)
        else:
            # Relocate output/config only; original Learner and original runner body.
            glob=dict(cr.simulate.__globals__);glob['ROOT']=ROOT
            ref=FunctionType(cr.simulate.__code__,glob,argdefs=cr.simulate.__defaults__)
            dest=ROOT/'results/parity'/p.name;ref(i['environment'],i['initialization'],i['rule'],dest)
            with np.load(p/'checkpoints.npz') as a,np.load(dest/'checkpoints.npz') as b:
                assert a.files==b.files and all(np.array_equal(a[k],b[k]) for k in a.files)
            for name in ('trace.jsonl.gz','assessments.jsonl.gz','cached_ledger.jsonl.gz'):
                assert list(jsonlines(p/name))==list(jsonlines(dest/name))
            assert json.loads((p/'boundaries.json').read_text())==json.loads((dest/'boundaries.json').read_text())
        parity.append(dict(**i,exact=True))
    for family,condition in (('original','unchanged'),('original','changed'),('calibration','versioned')):
        selected=[x for x in summaries if x['identity']['family']==family and x['identity']['condition']==condition]
        assert len({x['prefix_digest'] for x in selected})==1
    costs={fam:[s['cpu_seconds'] for s in summaries if s['identity']['family']==fam] for fam in ('original','calibration')}
    ledger=[json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    charged=sum(x['charged_cpu_seconds'] for x in ledger)
    # Twofold worst observed trajectory cost; reserve includes this gate process.
    projected=2*(288*max(costs['original'])+144*max(costs['calibration']))
    reserve=1200.;fits=charged+projected+reserve<7200
    save(ROOT/'verification/preflight.json',dict(full_balanced_parity=parity,checkpoint_continuation_runs=18,
        exact_common_prefixes=True,diagnostic_schema_checked=True,unit_tests=11,cpu_per_trajectory=costs,
        charged_before_gate_completion=charged,twofold_worst_cost_reporting_projection=projected,
        verification_analysis_reserve=reserve,projected_total=charged+projected+reserve,cpu_ceiling=7200,
        reporting_authorized_by_checks=fits,verified_unix=time.time()))
    assert fits,'Complete reporting projection exceeds resource gate'
    print(json.dumps(dict(parity_runs=len(parity),continuations=18,projected_total=charged+projected+reserve,gate='PASS')),flush=True)
if __name__=='__main__':main()
