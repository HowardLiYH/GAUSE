import copy
import inspect
import numpy as np
import pytest
from research.neural_pilot import core as n
from research.adaptive_modular_gause.core.update_rules import direction,clip
from research.adaptive_modular_gause_stage5a.environment import Environment,context,SCHEDULE
from research.adaptive_modular_gause_stage5a.state import Evidence,OBS,CAP,GLOBAL
from research.adaptive_modular_gause_stage5a.learner import Learner,MASK,COUNT_KEYS
from research.adaptive_modular_gause_stage5a.observers import assess,cached_diagnostics,classify

# Synthetic unit fixtures use a distinct, fixed seed domain and never select development seeds.
def fixture(): return Environment(992004),Learner(992005,'agem')
def advance(l,e,nsteps,observers=True):
    for _ in range(nsteps):
        t=int(l.e.g['t']);l.step(*e.packet(t))
        if observers and (t+1)%10==0: assess(l)
    return l

def test_exact_storage_and_parameters():
    _,l=fixture();assert l.theta.shape==(2,224) and l.theta.nbytes==3584
    assert (OBS.itemsize,CAP.itemsize,GLOBAL.itemsize)==(112,256,176)
    assert l.e.raw.nbytes==14336
    for a in (l.e.replay,l.e.discovery,l.e.audit,l.e.cap,l.e.g): assert np.shares_memory(a,l.e.raw)
    assert sum([l.e.replay.nbytes,l.e.discovery.nbytes,l.e.audit.nbytes,l.e.cap.nbytes,l.e.g.nbytes])==14336

def test_generator_equations_and_context():
    e,l=fixture();assert np.allclose(e.directions@e.directions.T,np.eye(5),atol=1e-14)
    u=np.array([[1.,2.,3.,4.,5.,6.,7.],[0.,0.,0.,0.,0.,0.,0.]])
    h=np.sin(1.5*u@e.directions.T)/np.sqrt((1-np.exp(-4.5))/2)
    f=e.means(u);assert np.allclose(f[:,0],h[:,0]);assert np.allclose(f[:,4],(h[:,0]+h[:,4])/np.sqrt(2))
    assert np.allclose(f[:,1],(h[:,0]+.5*h[:,1])/np.sqrt(1.25));assert np.allclose(f[:,2],(h[:,0]+.5*h[:,2])/np.sqrt(1.25))
    assert np.allclose(f[:,3],(h[:,3]+h[:,4])/np.sqrt(2))
    for s in range(5): assert context(e.batch(s,16,999)[0])==s
    assert context(e.batch(0,16,999,unknown=True)[0]) is None
    assert SCHEDULE==(0,1,2,3,4,1,0,2,3,4,0,1)

def test_channel_and_version_separation():
    e,l=fixture();advance(l,e,2,False);before=l.e.raw.copy();old=l.e.discovery[0].copy()
    z,y=e.batch(4,16,999);qz,qy=e.batch(4,16,998);l.step(z,y,qz,qy)
    assert np.array_equal(l.e.discovery[0],old)
    assert l.e.cap[0]['protection']==0 and l.e.g['pointers'][0]==4
    assert l.e.cap[0]['count'][1]==8 and l.e.cap[4]['count'][1]==4
    with pytest.raises(ValueError): l.e.insert(0,1,qz[:4],qy[:4],3)
    qz[:,11]=0
    with pytest.raises(ValueError): l.e.insert(None,1,qz[:4],qy[:4],3)
    assert l.e.validate()

def test_audit_consumption_and_refresh():
    e,l=fixture();advance(l,e,2,False);a=l.e.audit[0].copy();assert l.e.audit_ready(0)
    advance(l,e,1,False);assert np.array_equal(a,l.e.audit[0])
    l.e.consume(0)
    with pytest.raises(ValueError): l.e.consume(0)
    advance(l,e,1,False);assert not l.e.audit_ready(0) and l.e.cap[0]['count'][2]==4
    advance(l,e,1,False);assert l.e.audit_ready(0) and l.e.cap[0]['audit_block']==2
    assert set(a['id']).isdisjoint(l.e.audit[0]['id'])
    assert l.e.cap[0]['refresh_wait_total']==2

def test_pre_target_serving_pre_update_ema_post_diagnostic():
    e,l=fixture();z,y,qz,qy=e.packet(0);l.e.cap[0]['ema']=[.1,4.]
    before=l.theta.copy();old=l.e.cap[0]['ema'].copy()
    expected=np.array([np.mean((n.forward(th,qz[:8],MASK)-qy[:8])**2) for th in before])
    record=l.step(z,y,qz,qy)
    assert record['server']==0;assert np.allclose(record['score_pre'],expected)
    assert np.allclose(l.e.cap[0]['ema'],.8*old+.2*expected)
    assert np.isclose(record['score_post'],np.mean((n.forward(l.theta[0],qz[:8],MASK)-qy[:8])**2))
    other=Learner(992005,'agem');other.e.cap[0]['ema']=[.1,4.]
    assert other.step(z,-100*y,qz,-100*qy)['server']==0

def test_matching_latest_version_and_two_each():
    e,l=fixture();l.e.g['t']=100;l.e.g['previous']=0
    l.e.cap['ema']=[[.1,10],[.1,10],[10,.1],[10,.1],[10,.1]]
    z,y=e.batch(4,16,999);qz,qy=e.batch(4,16,998)
    r=l.step(z,y,qz,qy)
    assert r['pointers']==[4,1,2,3]
    expected,_=n.matching_assignment(l.e.cap['ema'][l.e.g['pointers']].T,np.array([0,1,0,1]),np.arange(2),.1)
    assert np.array_equal(l.owner,expected) and np.bincount(l.owner).tolist()==[2,2]

def test_gradient_numerical_and_projection():
    e,l=fixture();z,y,_,_=e.packet(0);th=l.theta[0];g=n.gradient(th,z,y,MASK)
    for j in (0,8,191,192,207,208,223):
        a=th.copy();b=th.copy();a[j]+=1e-6;b[j]-=1e-6
        numeric=(np.mean((n.forward(a,z,MASK)-y)**2)-np.mean((n.forward(b,z,MASK)-y)**2))/2e-6
        assert np.isclose(g[j],numeric,atol=1e-7)
    d,info=direction(np.array([-2.,3.]),np.array([1.,0.]),'agem')
    assert np.allclose(d,[0,3]) and info['projected'];assert clip(d,1)[0]@np.array([1.,0.])>=0
    assert np.allclose(direction(g,np.zeros_like(g),'agem')[0],g)

def test_replay_excludes_current_and_assessment():
    e,l=fixture();advance(l,e,3,False)
    l.e.cap[0]['protection']=0
    rows,kk=l.sample(0,4,3)
    assert len(rows)==7 and np.all(kk==0) and np.all(rows['id']%64<16)
    assert len(l.sample(0,0,3)[0])==0

def test_observer_noninterference_and_scoring_channel_isolation():
    e,a=fixture();b=Learner(992005,'agem')
    for t in range(120):
        packet=e.packet(t);ra=a.step(*packet)
        z,y,qz,qy=packet;qz=qz.copy();qy=qy.copy();qy[8:]+=12345
        rb=b.step(z,y,qz,qy)
        if (t+1)%10==0: assess(a)
        assert np.array_equal(a.theta,b.theta) and np.array_equal(a.owner,b.owner)
        assert np.array_equal(a.e.cap['ema'],b.e.cap['ema']) and ra['server']==rb['server']
    assert np.array_equal(a.e.replay,b.e.replay)

def test_checkpoint_reproduction_with_observers():
    e,l=fixture();advance(l,e,20);r=Learner.restore(l.seed,l.rule,l.snapshot())
    advance(l,e,20);advance(r,e,20)
    for k,v in l.snapshot().items(): assert np.array_equal(v,r.snapshot()[k],equal_nan=True)

def test_current_loss_statistics_and_freshness():
    e,l=fixture();advance(l,e,10,False);rows=assess(l)
    row=next(x for x in rows if x['capability']==0 and x['expert']==0)
    data=l.e.discovery[0];loss=(n.forward(l.theta[0],data['z'],MASK)-data['y'])**2
    assert np.isclose(row['estimates'][1],loss.mean())
    assert np.isclose(row['variance'],loss.var(ddof=1)) and np.isclose(row['standard_error'],loss.std(ddof=1)/np.sqrt(8))
    assert row['model_update_age']==0 and row['distinct_observations']==8
    advance(l,e,5,False);cache=cached_diagnostics(l)
    assert next(x for x in cache if x['capability']==0 and x['expert']==0)['status']=='stale'
    assert classify(.2,.3,.5,True)=='uncertain'
    assert classify(.1,.01,.5,True)=='adequate'

def test_joint_audit_once_and_no_free_dormant_refresh():
    e,l=fixture();advance(l,e,10,False)
    l.theta.fill(0);l.e.discovery[0]['y']=.01;l.e.audit[0]['y']=.01;l.e.cap[0]['zero_sum']=64
    out=assess(l);qs=[x for x in out if x['capability']==0]
    assert all(x['audit_queried'] for x in qs) and l.e.cap[0]['audit_queries']==1
    assert all(x['statuses']['0.5'][3]=='adequate' for x in qs)
    out2=assess(l);assert not any(x['audit_queried'] for x in out2)
    assert all(x['statuses']['0.5'][3]=='audit_unavailable' for x in out2 if x['capability']==0)
    z,y=e.batch(1,16,999);qz,qy=e.batch(1,16,998);l.step(z,y,qz,qy)
    assert not l.e.audit_ready(0)

def test_no_evaluator_argument_and_unknown_certification():
    from research.adaptive_modular_gause_stage5a.runner import boundary
    e,l=fixture();assert list(inspect.signature(l.step).parameters)==['z','y','qz','qy']
    before=l.e.raw.copy();r=boundary(l,e.probes(8),e.unknown_probes(8),0,'before')
    assert np.array_equal(before,l.e.raw) and not r['unknown_certified'] and r['unknown_status']=='version_unknown'
    with pytest.raises(ValueError):
        z,y=e.batch(0,16,999,unknown=True);l.step(z,y,z,y)

def test_exact_resource_counters_for_single_step():
    e,l=fixture();l.step(*e.packet(0));c=dict(zip(COUNT_KEYS,map(int,l.counts)))
    assert c['prediction_examples']==32 and c['score_pre_examples']==16 and c['score_post_examples']==8
    assert c['current_forward_examples']==c['current_backward_examples']==16
    assert c['memory_forward_examples']==0 and c['commits']==1
