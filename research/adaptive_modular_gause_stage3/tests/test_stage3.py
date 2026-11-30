import copy
import numpy as np
import pytest
from research.adaptive_modular_gause_stage3 import core as c
from research.quality_gate import core as q


@pytest.fixture(scope='module')
def stream():return c.n.Stream(26001,True,c.CFG)


def compare_causal(a,b):
    for key in b:
        if key!='resource_counts':np.testing.assert_array_equal(a[key],b[key])


@pytest.mark.parametrize('policy,base',[('gated_continuous','gated'),('matching','matching')])
@pytest.mark.parametrize('rule',c.RULES)
def test_exact_stage2_parity_full_trajectory(stream,policy,base,rule):
    a=c.simulate(stream,policy,rule,0)
    b=c.s2.simulate(stream,base,rule,0)
    compare_causal(a[0],b[0])
    for key in ('loss','winner_id','server_id','sample_ids','sample_tasks','loga','ema','projected'):
        np.testing.assert_array_equal(a[1][key],b[1][key])
    assert len(a[2]['evaluations'])==54 and len(a[2]['intervals'])==90


def test_continuous_competence_preserved(stream):
    a=c.simulate(stream,'competence_continuous','sgd',0,stop_at=240)
    b=q.simulate(stream,'competence',0,c.CFG,stop_at=240,diagnostics=False)
    for key in ('theta','ema','loga','owner','counts','last','seen'):np.testing.assert_array_equal(a[0][key],b[0][key])
    for key in ('loss','winner_id','server_id'):np.testing.assert_array_equal(a[1][key][:240],b[1][key][:240])


@pytest.mark.parametrize('policy',c.POLICIES)
def test_prefix_identity(stream,policy):
    a=c.simulate(stream,'gated_continuous','sgd',0,stop_at=100)
    for rule in c.RULES:
        b=c.simulate(stream,policy,rule,0,stop_at=100)
        for key in a[0]:
            if key!='s3_policy':np.testing.assert_array_equal(a[0][key],b[0][key])
        for key in a[1]:np.testing.assert_array_equal(a[1][key],b[1][key])
        assert a[2]==b[2]


@pytest.mark.parametrize('policy',['gated_persistent','competence_persistent'])
def test_interval_and_immediate_transition_without_schedule(policy):
    state=c.new_state(0,policy)
    decisions=[]
    for task in [0]*7+[1]*12+[2]*2:
        t=len(decisions);losses=np.array([0.,10.]) if t%2==0 else np.array([10.,0.])
        winner,*_=c.allocate(state,task,losses,c.base_system(policy),.4)
        decisions.append((task,winner,int(state['s3_latest'][0])))
    assert [i for i,v in enumerate(decisions) if v[2]]==[0,7,17,19]
    assert len({v[1] for v in decisions[7:17]})==1


def test_gate_only_guaranteed_at_selection():
    state=c.new_state(0,'gated_persistent');state['loga'][:]=np.log(.25)
    first=c.allocate(state,0,np.array([0.,10.]),'gated',.5)[0]
    second=c.allocate(state,0,np.array([10.,0.]),'gated',.5)[0]
    assert first==second==0
    assert state['s3_latest'][5]==1 and state['s3_latest'][7]==1
    assert state['s3_latest'][6]>.8


def test_original_module_not_mutated():
    from research.adaptive_modular_gause.core.allocation import allocate
    assert c.s2.allocate is allocate
    assert c.update_kernel.__code__ is c.s2.step.__code__
    assert c.update_kernel.__globals__ is not c.s2.step.__globals__


@pytest.mark.parametrize('policy',c.POLICIES)
def test_resume_inside_commitment_exact(stream,policy,tmp_path):
    path=tmp_path/'c.npz'
    a=c.simulate(stream,policy,'agem',0,stop_at=240)
    c.simulate(stream,policy,'agem',0,checkpoint=path,stop_at=137)
    b=c.simulate(stream,policy,'agem',0,checkpoint=path,stop_at=240)
    for j in (0,1):
        for key in a[j]:np.testing.assert_array_equal(a[j][key],b[j][key])
    assert a[2]==b[2]


@pytest.mark.parametrize('policy',['gated_persistent','competence_persistent'])
def test_identity_permutation_and_observer_noninterference(stream,policy):
    a=c.simulate(stream,policy,'agem',0,stop_at=240)
    b=c.simulate(stream,policy,'agem',0,stop_at=240,permute=True)
    np.testing.assert_array_equal(a[0]['theta'],b[0]['theta'][::-1])
    np.testing.assert_array_equal(a[1]['loss'],b[1]['loss'])
    poisoned=copy.copy(stream);poisoned.dz=stream.dz*2;poisoned.dy=stream.dy+100
    poisoned.ez=stream.ez*3;poisoned.ey=stream.ey-100
    for observed in (True,False):
        b=c.simulate(poisoned,policy,'agem',0,stop_at=240,diagnostics_enabled=observed)
        compare_causal(a[0],b[0])
        for key in ('loss','winner_id','server_id','sample_ids'):np.testing.assert_array_equal(a[1][key],b[1][key])


def test_reassessment_counts_and_unchanged_update_contract(stream):
    for policy in c.POLICIES:
        state,trace,events=c.simulate(stream,policy,'agem',0,stop_at=200)
        assert trace['reassess'][100:200].sum()==(10 if policy.endswith('persistent') else 100)
        assert state['counts'].sum()==200 and state['theta'].size==448
        assert c.resources.summary(state)['commits']==200
        for t in range(200):
            used=trace['sample_ids'][t]>=0
            assert np.all(trace['sample_ids'][t,used]<16*t)
            assert stream.regimes[t] not in trace['sample_tasks'][t,used]


def test_prediction_is_chosen_before_current_target(stream):
    state,_,_=c.simulate(stream,'gated_persistent','sgd',0,stop_at=100)
    tape=c.tapes(0,900);t=100
    def invoke(y):
        return c.step(copy.deepcopy(state),1,stream.z[t],y,stream.qz[t],stream.qy[t],
          'gated_persistent','agem',tape['serving'][t],tape['allocation'][t],tape['replay_priority'][t],tape['replay_task_order'][t])[0]
    assert invoke(stream.y[t])['server_id']==invoke(np.full(16,1e4))['server_id']
