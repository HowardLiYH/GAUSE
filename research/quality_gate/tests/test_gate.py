import copy
from dataclasses import replace
import numpy as np
import pytest
from research.quality_gate.core import *

SHORT=replace(CFG,block=4,batch=4,eval_size=8,diag_size=4)


def equal_state(a,b):
    for key in a:np.testing.assert_array_equal(a[key],b[key])


def test_gate_feasibility_and_immediate_guarantee():
    random=np.random.default_rng(1)
    for _ in range(500):
        q=random.random(5);loga=np.log(random.dirichlet(np.ones(7),size=5))
        d=choices(q,loga,3,np.arange(5),.37,delta=.05)
        assert d['eligible'].any() and q[d['gated']]>=q.max()-.05
        assert q[choices(q,loga,3,np.arange(5),.37,delta=0)['gated']]==q.max()
        assert choices(q,loga,3,np.arange(5),.37,delta=1)['gated']==d['original']
    with pytest.raises(ValueError):choices(np.array([.1,.2]),np.log(np.ones((2,4))/4),0,[0,1],.5,delta=-1)


def test_inclusive_gate_boundary_and_identity_ties():
    loga=np.log(np.array([[.97,.01,.01,.01],[.01,.97,.01,.01]]))
    assert choices(np.array([.8,.75]),loga,1,[0,1],.5)['gated']==1
    assert choices(np.array([.8,np.nextafter(.75,0)]),loga,1,[0,1],.5)['gated']==0
    q=np.array([.8,.8]);flat=np.log(np.ones((2,4))/4)
    a=choices(q,flat,1,[0,1],.1);b=choices(q[::-1],flat[::-1],1,[1,0],.1)
    assert [0,1][a['gated']]==[1,0][b['gated']]


@pytest.mark.parametrize('arm,old_arm',[('original','v4_derived'),('competence','competence'),('matching','matching')])
def test_unmodified_baseline_step_matches_prior_implementation(arm,old_arm):
    stream=n.Stream(2,True,SHORT);a=n.new_state(3,'homogeneous','v4_derived',SHORT);b=copy.deepcopy(a)
    tape=tapes(3,stream.T)
    for t,r in enumerate(stream.regimes):
        args=(int(r),stream.z[t],stream.y[t],stream.qz[t],stream.qy[t])
        actual=step(a,*args,arm,SHORT,tape['serving'][t],tape['allocation'][t])
        expected=n.step(b,*args,'homogeneous',old_arm,SHORT,tape['serving'][t],tape['allocation'][t])
        equal_state(a,b)
        for key in ('loss','all_loss','winner_id','server_id','q_post','grad_norm','map_switches','recipient_switch'):
            np.testing.assert_array_equal(actual[key],expected[key])


def test_seed_selection_and_noise_condition_pairing():
    selection=select_environments();assert len(selection['environments'])==6
    assert all(sum(e['group']==g for e in selection['environments'])==2 for g in ('0011','0101','0110'))
    a=n.Stream(0,False,SHORT);b=n.Stream(0,True,SHORT);na=NoiseProbes(a);nb=NoiseProbes(b)
    np.testing.assert_array_equal(na.z,nb.z)
    changed=(a.regimes==0)&(np.arange(a.T)>=4*SHORT.block)
    np.testing.assert_array_equal(na.y[:,~changed],nb.y[:,~changed])
    assert not np.array_equal(na.y[:,changed],nb.y[:,changed])
    assert not np.array_equal(na.z[0],na.z[1])


@pytest.mark.parametrize('arm',ARMS)
def test_shared_A_prefix_forced_identity_and_fork(arm):
    stream=n.Stream(0,True,SHORT)
    prefix=simulate(stream,'original',0,SHORT,stop_at=SHORT.block)
    saved=copy.deepcopy(prefix)
    state,trace,events=simulate(stream,arm,0,SHORT,start=prefix)
    assert np.all(trace['winner_id'][:SHORT.block]==0)
    for key in trace:np.testing.assert_array_equal(trace[key][:SHORT.block],prefix[1][key][:SHORT.block])
    equal_state(prefix[0],saved[0]);equal_state(prefix[1],saved[1]);assert prefix[2]==saved[2]
    assert state['counts'].sum()==stream.T and state['theta'].size==448
    if arm=='gated':assert trace['quality_shortfall'][SHORT.block:].max()<=.05+1e-12


@pytest.mark.parametrize('arm',ARMS)
def test_diagnostics_and_shadow_do_not_change_learning(arm):
    stream=n.Stream(1,True,SHORT)
    a=simulate(stream,arm,2,SHORT)
    b=simulate(stream,arm,2,SHORT,diagnostics=False,shadow=False)
    equal_state(a[0],b[0])
    for key in ('loss','winner_id','server_id','loga','ema','quality','eligibility'):
        np.testing.assert_array_equal(a[1][key],b[1][key])


@pytest.mark.parametrize('arm',ARMS)
def test_resume_and_label_permutation(tmp_path,arm):
    stream=n.Stream(1,True,SHORT);expected=simulate(stream,arm,2,SHORT)
    ck=tmp_path/'checkpoint.npz';simulate(stream,arm,2,SHORT,checkpoint=ck,stop_at=7)
    got=simulate(stream,arm,2,SHORT,checkpoint=ck)
    equal_state(got[0],expected[0]);equal_state(got[1],expected[1]);assert got[2]==expected[2]
    with pytest.raises(ValueError,match='identity mismatch'):simulate(stream,arm,3,SHORT,checkpoint=ck)
    permuted=simulate(stream,arm,2,SHORT,permute=True)
    np.testing.assert_array_equal(expected[0]['theta'],permuted[0]['theta'][::-1])
    for key in ('loss','winner_id','server_id','original_id','gated_id','competence_id','incumbent'):
        np.testing.assert_array_equal(expected[1][key],permuted[1][key])


def test_phase_and_incumbent_frozen_across_visit():
    assert [phase(b,True) for b in range(9)]==[0,1,1,1,3,2,2,2,3]
    trace={'winner_id':np.array([0,0,1,1, 0,0,0,0, 1,1,1,1, 0,0,0,0, 0,0,0,0])}
    assert incumbent(trace,1,4)==-1
    assert incumbent(trace,4,4)==1  # A's previous visit has a tie, last recipient wins.


def test_shadow_is_original_winner_update_on_preupdate_copy():
    stream=n.Stream(0,False,SHORT);prefix=simulate(stream,'original',0,SHORT,stop_at=4)
    state=prefix[0];state['theta'][:]=0
    # Learner 0 predicts zero; learner 1 predicts a large constant. Affinity favors the unused learner for B.
    state['theta'][1,12*16:13*16]=1;state['theta'][1,13*16:]=1
    state['loga'][0]=np.log([1-3e-12,1e-12,1e-12,1e-12]);state['loga'][1]=np.log([.25]*4)
    before=copy.deepcopy(state);t=4;tape=tapes(0,stream.T)
    _,trace,_=simulate(stream,'gated',0,SHORT,start=prefix,stop_at=5)
    assert trace['shadow_applicable'][t]==1
    n.step(before,1,stream.z[t],stream.y[t],stream.qz[t],stream.qy[t],'homogeneous','v4_derived',SHORT,
           tape['serving'][t],tape['allocation'][t])
    expected=n.competence_matrix(before,stream.dz,stream.dy,'homogeneous','v4_derived')
    np.testing.assert_array_equal(trace['shadow_after'][t],expected)


def test_serving_is_chosen_before_current_targets():
    stream=n.Stream(0,False,SHORT);state=n.new_state(0,'homogeneous','v4_derived',SHORT)
    state['ema'][:,0]=[0,100]
    pred,_=n.predictions(state,stream.z[0],n.masks(state,'homogeneous','v4_derived'))
    expected=float(np.mean((pred[:,0]-stream.y[0])**2))
    result=step(state,0,stream.z[0],stream.y[0],stream.qz[0],stream.qy[0],'gated',SHORT,.5,.5)
    assert result['server_id']==0 and result['loss']==expected
