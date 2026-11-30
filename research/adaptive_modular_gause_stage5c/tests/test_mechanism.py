import copy,inspect
import numpy as np
from research.neural_pilot import core as n
from research.adaptive_modular_gause.core import engine as original
from research.adaptive_modular_gause.core.update_rules import direction,clip
from research.adaptive_modular_gause_stage5a.environment import Environment
from research.adaptive_modular_gause_stage5a.learner import Learner
from research.adaptive_modular_gause_stage5c.allocator import MAPS,assignment,separable
from research.adaptive_modular_gause_stage5c.adapters import original_simulator,calibration_class

def equal(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,np.ndarray):return np.array_equal(a,b,equal_nan=True)
    return a==b

def test_map_counts_and_historical_order():
    assert tuple(MAPS['balanced'])==n.MAPS
    assert [len(MAPS[x]) for x in MAPS]==[6,14,16]
    assert set(MAPS['balanced'])<set(MAPS['nonempty'])<set(MAPS['unrestricted'])

def test_monotonic_minimum_and_separable_solution():
    rng=np.random.default_rng(6402)
    for _ in range(300):
        c=rng.integers(-4,9,size=(2,4)).astype(float);old=np.array(MAPS['unrestricted'][rng.integers(16)])
        values=[assignment(c,old,[0,1],.25,p)[1].min() for p in MAPS]
        assert values[0]>=values[1]>=values[2]
        m,_=assignment(c,old,[0,1],.25,'unrestricted');assert np.array_equal(m,separable(c,old,[0,1],.25))

def test_exact_switch_boundary_and_tie_order():
    c=np.array([[1.,1.,1.,1.],[.75,.75,.75,.75]]);old=np.zeros(4,dtype=int)
    assert np.array_equal(assignment(c,old,[0,1],.25,'unrestricted')[0],old)
    c[1]-=.01;assert np.array_equal(assignment(c,old,[0,1],.25,'unrestricted')[0],np.ones(4,dtype=int))
    for p in MAPS:
        for old in MAPS[p]:assert tuple(assignment(np.ones((2,4)),np.array(old),[0,1],0,p)[0])==old
        assert tuple(assignment(np.ones((2,4)),np.array([-1]*4),[0,1],0,p)[0])==MAPS[p][0]

def test_identity_storage_permutation():
    c=np.array([[.2,.3,.7,.8],[.5,.4,.1,.2]]);old=np.array([0,1,0,1])
    for p in MAPS:
        a,ac=assignment(c,old,[0,1],.03,p);b,bc=assignment(c[::-1],old,[1,0],.03,p)
        assert np.array_equal(a,b) and np.array_equal(ac,bc)

def test_unequal_and_concentration_counterexamples():
    c=np.array([[0.,0.,0.,1.],[1.,1.,1.,0.]]);old=np.array([0,1,0,1])
    assert assignment(c,old,[0,1],0,'balanced')[1].min()==.25
    assert assignment(c,old,[0,1],0,'nonempty')[1].min()==0
    concentrated=np.array([[0.,0.,0.,0.],[1.,1.,1.,1.]])
    assert tuple(assignment(concentrated,old,[0,1],0,'unrestricted')[0])==(0,0,0,0)
    assert tuple(assignment(concentrated[::-1],np.zeros(4,dtype=int),[0,1],.1,'unrestricted')[0])==(1,1,1,1)

def test_original_binding_and_partial_checkpoint():
    s=n.Stream(26005,True,original.CFG);fun=n.matching_assignment
    ref=original.simulate(s,'matching','agem',6402,stop_at=120)
    sim=original_simulator('balanced');got=sim(s,'matching','agem',6402,stop_at=120)
    assert equal(ref,got);assert n.matching_assignment is fun
    start=sim(s,'matching','agem',6402,stop_at=105)
    resumed=sim(s,'matching','agem',6402,start=start,stop_at=120)
    assert equal(got,resumed)

def test_shared_prefixes_and_identity_permutation_original():
    s=n.Stream(26005,False,original.CFG);prefix=None
    for p in MAPS:
        for rule in ('sgd','agem'):
            result=original_simulator(p)(s,'matching',rule,6402,stop_at=100)
            if prefix is None:prefix=result
            assert equal(prefix,result)
    a=original_simulator('unrestricted')(s,'matching','sgd',6402,stop_at=120)
    b=original_simulator('unrestricted')(s,'matching','sgd',6402,stop_at=120,permute=True)
    assert np.array_equal(a[0]['theta'],b[0]['theta'][::-1])
    assert np.array_equal(a[1]['winner_id'],b[1]['winner_id']) and np.array_equal(a[1]['server_id'],b[1]['server_id'])

def test_calibration_parity_versions_and_snapshot():
    env=Environment(51001);a=Learner(51008,'agem');b=calibration_class('balanced')(51008,'agem')
    for t in range(115):
        assert a.step(*env.packet(t))==b.step(*env.packet(t))
    assert equal(a.snapshot(),b.snapshot())
    saved=b.snapshot();c=calibration_class('balanced').restore(51008,'agem',saved)
    for t in range(115,120):b.step(*env.packet(t));c.step(*env.packet(t))
    assert equal(b.snapshot(),c.snapshot())
    # Existing A0 evidence must survive an observed A1 transition.
    old=b.e.replay[0].copy();z,y=env.batch(4,16,990);qz,qy=env.batch(4,16,991)
    b.step(z,y,qz,qy);assert b.e.g['pointers'][0]==4 and np.array_equal(old,b.e.replay[0])
    assert b.e.cap[0]['protection']>=0 and b.e.raw.nbytes==14336

def test_pre_target_serving_and_idle_expert_kept():
    env=Environment(51001);C=calibration_class('unrestricted');a=C(51008,'sgd');b=C(51008,'sgd')
    for obj in (a,b):obj.e.g['t']=100;obj.owner[:]=0;obj.e.cap['ema'][:]=[10.,0.]
    z,y,qz,qy=env.packet(0)
    ra=a.step(z,y,qz,qy);rb=b.step(z,y*1000,qz,qy*1000)
    assert ra['server']==rb['server']==1
    assert a.theta.shape==(2,224) and a.e.cap['ema_count'][0]==1
    assert a.counts[1]==16 # both experts scored on eight examples

def test_replay_projection_contract():
    d,info=direction(np.array([-2.,3.]),np.array([1.,0.]),'agem')
    assert np.array_equal(d,[0.,3.]) and info['projected']
    assert np.isclose((d@d)/13,9/13) and clip(d,1)[0]@np.array([1.,0.])>=0
    s=n.Stream(26005,False,original.CFG)
    state,trace,_=original_simulator('unrestricted')(s,'matching','agem',6402,stop_at=120)
    for t in range(120):
        ids=trace['sample_ids'][t];ids=ids[ids>=0]
        assert np.all(ids<t*16)
    assert state['theta'].size==448 and state['memory_z'].shape==(4,32,12)

def test_calibration_observer_and_evaluator_noninterference():
    from research.adaptive_modular_gause_stage5a.observers import assess
    env=Environment(51001);C=calibration_class('nonempty');a=C(51008,'agem');b=C(51008,'agem')
    for t in range(120):
        z,y,qz,qy=env.packet(t);mut=qy.copy();mut[8:]+=100
        ra=a.step(z,y,qz,qy);rb=b.step(z,y,qz,mut)
        if (t+1)%10==0:assess(a)
        assert np.array_equal(a.theta,b.theta) and np.array_equal(a.owner,b.owner) and ra['server']==rb['server']
    # Probe calculation is read-only and cannot be supplied to step's matching path.
    before=a.theta.copy();probe=np.ones((8,12));n.forward(a.theta[0],probe,np.zeros(16,dtype=bool))
    assert np.array_equal(a.theta,before)

def test_original_causal_server_and_observer_isolation():
    s=n.Stream(26005,False,original.CFG);sim=original_simulator('nonempty')
    a=sim(s,'matching','agem',6402,stop_at=120,diagnostics_enabled=True)
    b=sim(s,'matching','agem',6402,stop_at=120,diagnostics_enabled=False)
    for key in ('theta','ema','owner','memory_z','memory_y','protection'):
        assert np.array_equal(a[0][key],b[0][key])
    state=original.new_state(6402,'matching');tape=original.tapes(6402,900)
    other=copy.deepcopy(state)
    args=(0,s.z[0],s.y[0],s.qz[0],s.qy[0],'matching','sgd',tape['serving'][0],tape['allocation'][0],tape['replay_priority'][0],tape['replay_task_order'][0])
    r,_=original.step(state,*args,force_prefix=True)
    changed=list(args);changed[2]=s.y[0]*1000;changed[4]=s.qy[0]*1000
    rr,_=original.step(other,*changed,force_prefix=True)
    assert r['server_id']==rr['server_id']

def test_environment_aggregation_precedes_relative_effect():
    from research.adaptive_modular_gause_stage5c.analyze import aggregate,interval
    rows=[]
    for p,values in (('balanced',[1.,9.]),('nonempty',[2.,6.])):
        for ini,v in enumerate(values):rows.append(dict(identity=dict(family='fixture',condition='fixture',rule='sgd',policy=p,environment=1,initialization=ini),metrics={'mse_primary':v}))
    avg={r['policy']:r['mse_primary'] for r in aggregate(rows)}
    assert (avg['nonempty']-avg['balanced'])/avg['balanced']==-.2
    ci=interval([-1.,0.,1.]);assert ci['mean']==0 and ci['p']==1 and ci['lower']==-ci['upper']

def test_mixed_coordinate_ties_obey_global_incumbent_then_lexicographic_rule():
    # r0 strictly improves, r1 ties at its switching threshold. The old whole
    # map is not a minimizer, so the historical remaining-tie order picks r1=0.
    c=np.array([[0.,0.,0.,2.],[2.,1.,2.,0.]])
    old=np.array([1,1,0,1])
    got,_=assignment(c,old,[0,1],1.,'unrestricted')
    assert tuple(got)==(0,0,0,1)
    assert np.array_equal(got,separable(c,old,[0,1],1.))
    # Exact integer costs deliberately exercise mixed ties omitted by .25 fixtures.
    rng=np.random.default_rng(6402)
    for _ in range(300):
        c=rng.integers(-4,9,(2,4)).astype(float);old=np.array(MAPS['unrestricted'][rng.integers(16)])
        assert np.array_equal(assignment(c,old,[0,1],1.,'unrestricted')[0],separable(c,old,[0,1],1.))
