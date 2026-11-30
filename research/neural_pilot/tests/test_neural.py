from dataclasses import replace
import numpy as np
import pytest
from research.neural_pilot.core import *

SHORT=replace(Config(),block=3,batch=4,eval_size=8,diag_size=4)

@pytest.mark.parametrize('arch,mono,identity',[('homogeneous',False,0),('heterogeneous',False,1),('homogeneous',True,0),('heterogeneous',True,0)])
def test_derivative_by_finite_differences(arch,mono,identity):
    th=initialize(9,arch,mono,identity);m=activation_mask(arch,mono,identity)
    z=rng(1,1).normal(size=(5,12));y=rng(2,2).normal(size=5)
    g=gradient(th,z,y,m)
    for j in np.linspace(0,len(th)-1,32,dtype=int):
        plus=th.copy();minus=th.copy();plus[j]+=1e-6;minus[j]-=1e-6
        approx=(np.mean((forward(plus,z,m)-y)**2)-np.mean((forward(minus,z,m)-y)**2))/(2e-6)
        assert g[j]==pytest.approx(approx,abs=2e-7,rel=2e-5)

def test_exact_parameter_budgets_and_shared_interference():
    for arch in ('homogeneous','heterogeneous'):
        assert sum(initialize(1,arch,False,i).size for i in (0,1))==initialize(1,arch,True).size==448
    theta=initialize(2,'homogeneous',True);m=activation_mask('homogeneous',True)
    x=rng(3,1).normal(size=(8,8));a=with_label(x,0);b=with_label(x,1)
    old=forward(theta,a,m);theta-=.03*gradient(theta,b,np.ones(8),m)
    assert not np.allclose(old,forward(theta,a,m))

def test_stream_condition_pairing_and_drift():
    a,b=Stream(7,False,SHORT),Stream(7,True,SHORT)
    for k in ('z','qz','ez','ey','dz','dy','directions','target_family'):np.testing.assert_array_equal(getattr(a,k),getattr(b,k))
    mask=(a.regimes==0)&(np.arange(a.T)>=4*SHORT.block)
    np.testing.assert_array_equal(a.y[~mask],b.y[~mask]);assert not np.array_equal(a.y[mask],b.y[mask])

def test_matching_capacity_and_hysteresis_threshold():
    old=np.array(FIRST_FIT);C=np.ones((2,4))
    owner,_=matching_assignment(C,old,[0,1],.1);np.testing.assert_array_equal(owner,old)
    C[0,1]=.9;C[1,0]=.9
    owner,_=matching_assignment(C,old,[0,1],.2);np.testing.assert_array_equal(owner,old)
    owner,_=matching_assignment(C,old,[0,1],.01)
    assert (owner==0).sum()==(owner==1).sum()==2
    assert not np.array_equal(owner,old)
    perm,_=matching_assignment(C[::-1],old,[1,0],.01);np.testing.assert_array_equal(owner,perm)

@pytest.mark.parametrize('arm',ARMS)
def test_seed_zero_budget_and_repeat(arm):
    s=Stream(0,False,SHORT)
    a,ta,ea=simulate(s,'heterogeneous',arm,0)
    b,tb,eb=simulate(s,'heterogeneous',arm,0)
    assert a['counts'].sum()==s.T and a['theta'].size==448
    for k in ta:np.testing.assert_array_equal(ta[k],tb[k])
    assert ea==eb

@pytest.mark.parametrize('arm',ARMS)
def test_diagnostics_do_not_affect_training(arm):
    s=Stream(1,True,SHORT)
    a,ta,_=simulate(s,'heterogeneous',arm,2)
    b,tb,_=simulate(s,'heterogeneous',arm,2,diagnostics=False)
    np.testing.assert_array_equal(a['theta'],b['theta'])
    for k in ('loss','winner_id','server_id','loga','ema'):np.testing.assert_array_equal(ta[k],tb[k])

@pytest.mark.parametrize('arm',ARMS[:-1])
def test_learner_label_permutation_invariance(arm):
    s=Stream(1,True,SHORT)
    a,ta,_=simulate(s,'heterogeneous',arm,2)
    b,tb,_=simulate(s,'heterogeneous',arm,2,permute=True)
    np.testing.assert_array_equal(a['theta'],b['theta'][::-1])
    for k in ('loss','winner_id','server_id','assignment','tie_expected_loss'):np.testing.assert_array_equal(ta[k],tb[k])

@pytest.mark.parametrize('arm',ARMS)
def test_checkpoint_resume_exact(tmp_path,arm):
    s=Stream(1,True,SHORT)
    _,expected,ee=simulate(s,'homogeneous',arm,2)
    ck=tmp_path/'checkpoint.npz'
    simulate(s,'homogeneous',arm,2,checkpoint=ck,stop_at=4)
    _,actual,ae=simulate(s,'homogeneous',arm,2,checkpoint=ck)
    for k in expected:np.testing.assert_array_equal(actual[k],expected[k])
    assert ae==ee
    with pytest.raises(ValueError,match='identity mismatch'):simulate(s,'homogeneous',arm,3,checkpoint=ck)

def test_scored_prediction_precedes_update_and_target_routing():
    s=Stream(4,False,SHORT);state=new_state(5,'heterogeneous','competence',SHORT)
    state['ema'][:,0]=[0,100]
    pred,_=predictions(state,s.z[0],masks(state,'heterogeneous','competence'))
    expected=np.mean((pred[:,0]-s.y[0])**2)
    v=step(state,0,s.z[0],s.y[0],s.qz[0],s.qy[0],'heterogeneous','competence',SHORT,.5,.5)
    assert v['server_id']==0 and v['loss']==pytest.approx(expected)

def test_matching_does_not_use_true_families_or_evaluation():
    s=Stream(4,False,SHORT)
    a,ta,_=simulate(s,'heterogeneous','matching',5,diagnostics=False)
    s.family=np.array([99]*4);s.ey=np.ones_like(s.ey)*1e8;s.dy=np.ones_like(s.dy)*1e8
    b,tb,_=simulate(s,'heterogeneous','matching',5,diagnostics=False)
    np.testing.assert_array_equal(a['theta'],b['theta']);np.testing.assert_array_equal(ta['loss'],tb['loss'])

def test_dormancy_excludes_never_seen_tasks():
    m=dormant_mask([0,0,1,2,0])
    np.testing.assert_array_equal(m,[[False,False,False,False],[False,False,False,False],
                                  [True,False,False,False],[True,True,False,False],[False,True,True,False]])
