import copy
from dataclasses import replace
import numpy as np
import pytest
from research.interference_allocation import core as c
from research.quality_gate.core import step as prefix_step

SHORT=replace(c.CFG,block=4,batch=4,eval_size=8,diag_size=4)


def equal(a,b):
    assert a.keys()==b.keys()
    for k in a:np.testing.assert_array_equal(a[k],b[k])


def test_population_min_and_sum_positive_damage():
    before=np.array([[.2,.1,.8],[1.,.7,.3]])
    after=np.stack([before.copy(),before.copy()]);after[0,0]=[.4,.3,.2];after[1,1]=[.8,.8,.5]
    g,d,u,delta,p=c.objective(before,after,0,[True,True,True])
    np.testing.assert_allclose(g,[-.2,0]);np.testing.assert_allclose(d,[.2,.2]);np.testing.assert_allclose(p,[.1,0]);np.testing.assert_allclose(u,[-.4,-.2])
    # Learner 1 improves on current task, yet remains worse than learner 0: population gain is zero.
    assert before[1,0]-after[1,1,0]>.19 and g[1]==0
    # Min of task-averaged losses differs from per-example oracle losses.
    losses=np.array([[0,4],[4,0]])
    assert losses.mean(axis=1).min()==2 and losses.min(axis=0).mean()==0


def test_conservative_bound_random_populations():
    rng=np.random.default_rng(123)
    for _ in range(500):
        before=rng.random((3,5));after=rng.random((3,3,5));g,d,u,delta,p=c.objective(before,after,1,[1]*5)
        actual=before.min(axis=0).sum()-after.min(axis=1).sum(axis=1)
        np.testing.assert_allclose(actual,u+p,atol=1e-14);assert np.all(actual>=u-1e-14)


def test_fifo_only_assessment_and_partial_buffers():
    state=c.new_state(1);z=np.arange(12*16).reshape(16,12);y=np.arange(16)
    for t in range(3):c.append_memory(state,0,z+1000*t,y+100*t,t)
    assert state['mem_n'].tolist()==[32,0,0,0]
    np.testing.assert_array_equal(state['mem_y'][0],np.r_[y+100,y+200]);np.testing.assert_array_equal(state['mem_t'][0],np.repeat([1,2],16))
    data=c.datasets(state,0,z+5000,y+5000);assert set(data)=={0};np.testing.assert_array_equal(data[0][1],y+5000)
    c.append_memory(state,1,z[:3],y[:3],3);data=c.datasets(state,0,z,y);assert len(data[1][1])==3


def test_candidate_literal_sgd_and_rejection_isolation():
    stream=c.n.Stream(3,False,SHORT);state=c.new_state(7);saved=copy.deepcopy(state)
    mask=c.n.activation_mask('homogeneous',False,0)
    gradient=c.n.gradient(state['theta'][0],stream.z[0],stream.y[0],mask);norm=np.linalg.norm(gradient)
    expected=state['theta'][0]-SHORT.lr*gradient*min(1,SHORT.clip_norm/norm)
    got,_,_=c.candidate(state['theta'][0],stream.z[0],stream.y[0],mask,SHORT)
    np.testing.assert_allclose(got,expected,atol=1e-15);equal(state,saved)
    got[:]=900;equal(state,saved)


def test_negative_utilities_still_commit(monkeypatch):
    stream=c.n.Stream(2,False,SHORT);state=c.new_state(1);old=copy.deepcopy(state)
    def negative(before,after,r,seen):return np.array([-.1,-.2]),np.array([.5,0]),np.array([-.6,-.2]),np.zeros((2,4)),np.zeros(2)
    monkeypatch.setattr(c,'objective',negative)
    v,_=c.step(state,0,stream.z[0],stream.y[0],stream.qz[0],stream.qy[0],'utility',SHORT,.2,.2)
    assert v['all_negative']==1 and v['winner_id']==1 and state['counts'].sum()==1
    np.testing.assert_array_equal(state['theta'][0],old['theta'][0]);assert not np.array_equal(state['theta'][1],old['theta'][1])


def test_utility_ties_and_identity_rule():
    assert c.n.choose(np.zeros(2),[0,1],.1,True)==0
    assert [1,0][c.n.choose(np.zeros(2),[1,0],.1,True)]==0


def test_existing_matching_exact_and_prefix_exact():
    stream=c.n.Stream(2,True,SHORT);state=c.new_state(3,SHORT);old=c.n.new_state(3,'homogeneous','v4_derived',SHORT);tape=c.tapes(3,stream.T)
    for t,r in enumerate(stream.regimes):
        args=(int(r),stream.z[t],stream.y[t],stream.qz[t],stream.qy[t]);us=tape['serving'][t];ua=tape['allocation'][t]
        v,_=c.step(state,*args,'matching',SHORT,us,ua,force_id=0 if t<SHORT.block else None)
        if t<SHORT.block:w=prefix_step(old,*args,'original',SHORT,us,ua,force_id=0)
        else:w=c.n.step(old,*args,'homogeneous','matching',SHORT,us,ua)
        for key in old:np.testing.assert_array_equal(state[key],old[key])
        for key in ('loss','all_loss','winner_id','server_id','q_post','grad_norm','map_switches','recipient_switch'):np.testing.assert_array_equal(v[key],w[key])


def test_assessment_memory_never_changes_serving_ema_formula():
    stream=c.n.Stream(1,True,SHORT);a=c.new_state(2);b=copy.deepcopy(a);a['ema'][:,0]=[0,100];b['ema']=a['ema'].copy()
    va,_=c.step(a,0,stream.z[0],stream.y[0],stream.qz[0],stream.qy[0],'memory_matching',SHORT,.5,.5)
    vb,_=c.step(b,0,stream.z[0],stream.y[0],stream.qz[0],stream.qy[0]+100,'memory_matching',SHORT,.5,.5)
    np.testing.assert_array_equal(a['ema'],b['ema']);assert va['server_id']==vb['server_id']==0 and va['loss']==vb['loss']
    assert not np.array_equal(a['compat'],b['compat'])


def test_memory_matching_prior_current_and_inactive_columns():
    stream=c.n.Stream(2,False,SHORT);state=c.new_state(3);c.append_memory(state,0,stream.qz[0],stream.qy[0],0)
    data=c.datasets(state,1,stream.qz[4],stream.qy[4]);cost=np.zeros(len(c.COSTS),dtype=int);expected=c.assessment(state,data,cost)
    assert np.all(expected[:,2:]==SHORT.loss_scale)
    c.step(state,1,stream.z[4],stream.y[4],stream.qz[4],stream.qy[4],'memory_matching',SHORT,.5,.5)
    np.testing.assert_array_equal(state['compat'],expected)


def test_gain_and_utility_equal_preview_computation_and_access():
    stream=c.n.Stream(1,False,SHORT);state=c.new_state(2);c.append_memory(state,0,stream.qz[0],stream.qy[0],0);state['seen'][0]=1
    a=copy.deepcopy(state);b=copy.deepcopy(state);args=(1,stream.z[4],stream.y[4],stream.qz[4],stream.qy[4])
    va,ca=c.step(a,*args,'gain',SHORT,.5,.5);vb,cb=c.step(b,*args,'utility',SHORT,.5,.5)
    for key in ('native_costs','estimated_gain','estimated_damage','estimated_utility','assessment_before','assessment_after'):np.testing.assert_array_equal(va[key],vb[key])
    assert va['native_costs'][2]==2 and a['counts'].sum()==b['counts'].sum()==1
    np.testing.assert_array_equal(a['theta'][va['winner_id']],ca['candidates'][va['winner_id']])
    np.testing.assert_array_equal(b['theta'][vb['winner_id']],cb['candidates'][vb['winner_id']])


@pytest.mark.parametrize('arm',c.ARMS)
def test_diagnostics_noninterference_and_native_counts(arm):
    stream=c.n.Stream(1,True,SHORT);a=c.simulate(stream,arm,2,SHORT);b=c.simulate(stream,arm,2,SHORT,diagnostics=False)
    equal(a[0],b[0])
    for key in ('loss','winner_id','server_id','ema','loga','native_costs','estimated_utility'):np.testing.assert_array_equal(a[1][key],b[1][key])
    expected=SHORT.block+(stream.T-SHORT.block)*(2 if arm in ('gain','utility') else 1)
    assert a[1]['native_costs'][:,2].sum()==expected and a[1]['candidate_commit_error'].max()==0


@pytest.mark.parametrize('arm',c.ARMS)
def test_shared_prefix_resume_and_permutation(tmp_path,arm):
    stream=c.n.Stream(1,True,SHORT);prefix=c.simulate(stream,'matching',2,SHORT,stop_at=4);snapshot=copy.deepcopy(prefix)
    a=c.simulate(stream,arm,2,SHORT,start=prefix);equal(prefix[0],snapshot[0]);equal(prefix[1],snapshot[1]);assert prefix[2]==snapshot[2]
    for key in a[1]:np.testing.assert_array_equal(a[1][key][:4],prefix[1][key][:4])
    path=tmp_path/'checkpoint.npz';c.simulate(stream,arm,2,SHORT,start=prefix,checkpoint=path,stop_at=7)
    b=c.simulate(stream,arm,2,SHORT,start=prefix,checkpoint=path);equal(a[0],b[0]);assert a[2]==b[2]
    for key in a[1]:
        if not key.endswith('_cpu'):np.testing.assert_array_equal(a[1][key],b[1][key])
    with pytest.raises(ValueError):c.simulate(stream,arm,3,SHORT,checkpoint=path)
    p=c.simulate(stream,arm,2,SHORT,permute=True);np.testing.assert_array_equal(a[0]['theta'],p[0]['theta'][::-1])
    for key in ('loss','winner_id','server_id','gain_id','utility_id','reference_utility_id'):np.testing.assert_array_equal(a[1][key],p[1][key])


def test_fifo_refresh_after_drift_without_signal():
    stream=c.n.Stream(1,True,SHORT);state,tr,_=c.simulate(stream,'gain',2,SHORT,stop_at=4*SHORT.block+2)
    # Only assessment observations enter; gradient batches are disjoint.
    assert not np.array_equal(stream.z,stream.qz)
    q=np.concatenate([stream.qy[t] for t,r in enumerate(stream.regimes[:state['t']]) if r==0])[-32:]
    np.testing.assert_array_equal(state['mem_y'][0,:len(q)],q)
    assert state['mem_t'][0,:state['mem_n'][0]].max()==state['t']-1


def test_seed_selection_fresh_balanced():
    result=c.select_environments();assert len(result['environments'])==6
    assert all(sum(e['group']==g for e in result['environments'])==2 for g in ('0011','0101','0110'))
    assert all(e['seed']>=16001 for e in result['environments'])


def test_complete_trace_has_no_obsolete_unpopulated_fields():
    stream=c.n.Stream(17001,False,SHORT)
    for arm in c.ARMS:
        _,trace,_=c.simulate(stream,arm,4701,SHORT)
        assert 'scores' not in trace
        assert all(np.isfinite(value).all() for value in trace.values())


def test_preflight_assessment_serializes_numpy_checks(tmp_path,monkeypatch):
    from research.interference_allocation import study
    import json
    monkeypatch.setattr(study,'BASE',tmp_path)
    rows=[]
    for j,arm in enumerate(c.ARMS*2):
        folder=tmp_path/'preflight/runs'/str(j);folder.mkdir(parents=True)
        x=np.tile(np.arange(110,dtype=float)[:,None]%3,(1,2))
        np.savez(folder/'trace.npz',candidate_commit_error=np.zeros(110),estimated_damage=x,reference_damage=x,estimated_gain=x,reference_gain=x)
        rows.append(dict(run_id=str(j),identity=dict(arm=arm)))
    (tmp_path/'preflight/runs.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    result=study.assess_preflight(dict(cumulative_experiment_cpu_seconds=400,worst_cell_cpu_seconds=5))
    assert not result['passed']  # 80 candidate observations is below the locked 100 minimum.
    assert all(type(v) is bool for v in result['checks'].values())
    assert json.loads((tmp_path/'preflight/assessment.json').read_text())==result
