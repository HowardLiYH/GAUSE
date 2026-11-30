import copy
from dataclasses import replace
import numpy as np
import pytest
from research.privileged_rollout import core as p
c=p.c;n=p.n
SHORT=replace(c.CFG,block=3,batch=4,diag_size=4,eval_size=8)

def equal(a,b):
    assert a.keys()==b.keys()
    for k in a:np.testing.assert_array_equal(a[k],b[k])

def fixture(changed=False,permute=False):
    stream=n.Stream(18001,changed,SHORT);prefix=c.simulate(stream,'matching',4801,SHORT,stop_at=SHORT.block,permute=permute)
    return stream,prefix

def test_information_only_intervention_with_identical_data():
    stream,prefix=fixture(True);a=copy.deepcopy(prefix[0]);b=copy.deepcopy(a);tape=c.tapes(4801,stream.T)
    for t in range(SHORT.block,stream.T):
        r=int(stream.regimes[t]);args=(r,stream.z[t],stream.y[t],stream.qz[t],stream.qy[t]);data=c.datasets(b,r,stream.qz[t],stream.qy[t])
        x,_=c.step(a,*args,'utility',SHORT,tape['serving'][t],tape['allocation'][t])
        y,_=p.step(b,*args,data,SHORT,tape['serving'][t],tape['allocation'][t]);equal(a,b)
        for k in ('loss','winner_id','server_id','estimated_gain','estimated_damage','estimated_utility','estimated_delta','q_post','individual_gain'):np.testing.assert_array_equal(x[k],y[k])
        # Additional ordinary q-post forward is an accounting difference, not another gradient.
        assert y['native_costs'][2]==x['native_costs'][2]==2

def test_fresh_samples_reproducible_distinct_and_observed_only():
    stream,prefix=fixture();s=p.FreshAssessments(stream,8);a=s.at(3,1,[1,0,0,0]);b=s.at(3,1,[1,0,0,0]);d=s.at(4,1,[1,1,0,0])
    assert set(a)=={0,1};np.testing.assert_array_equal(p.data_digest(a),p.data_digest(b));assert not np.array_equal(p.data_digest(a),p.data_digest(d))
    for task,(z,y) in a.items():
        assert z.shape==(8,12) and y.shape==(8,) and not z.flags.writeable and not y.flags.writeable
        assert np.all(z[:,8+task]==1) and not np.array_equal(z[:4],stream.qz[3])
        assert not np.array_equal(z[:4],stream.dz[task]) and not np.array_equal(z,stream.ez[task])

def test_no_future_drift_information():
    a,_=fixture(False);b,_=fixture(True);sa=p.FreshAssessments(a,8);sb=p.FreshAssessments(b,8)
    for t in range(4*SHORT.block):
        r=int(a.regimes[t]);seen=np.bincount(a.regimes[:t],minlength=4)>0
        np.testing.assert_array_equal(p.data_digest(sa.at(t,r,seen)),p.data_digest(sb.at(t,r,seen)))
    da=sa.at(4*SHORT.block,0,[1]*4);db=sb.at(4*SHORT.block,0,[1]*4)
    for s in range(4):
        np.testing.assert_array_equal(da[s][0],db[s][0])
        if s:np.testing.assert_array_equal(da[s][1],db[s][1])
    assert not np.array_equal(da[0][1],db[0][1])

def test_future_teacher_parameters_cannot_change_earlier_samples():
    stream,_=fixture(True);other=copy.deepcopy(stream);other.directions=np.array(other.directions);other.directions[4]*=100
    a=p.FreshAssessments(stream,8);b=p.FreshAssessments(other,8)
    np.testing.assert_array_equal(p.data_digest(a.at(11,3,[1]*4)),p.data_digest(b.at(11,3,[1]*4)))

def test_candidate_commit_rejection_and_rng_isolation():
    stream,prefix=fixture();state=copy.deepcopy(prefix[0]);before=copy.deepcopy(state);t=SHORT.block;r=int(stream.regimes[t]);data=p.FreshAssessments(stream,8).at(t,r,state['seen']>0)
    global_rng=np.random.get_state();v,ctx=p.step(state,r,stream.z[t],stream.y[t],stream.qz[t],stream.qy[t],data,SHORT,.4,.4)
    after_rng=np.random.get_state()
    for a,b in zip(global_rng,after_rng):np.testing.assert_array_equal(a,b)
    winner=v['winner_id'];other=1-winner;np.testing.assert_array_equal(state['theta'][winner],ctx['candidates'][winner]);np.testing.assert_array_equal(state['theta'][other],before['theta'][other])
    grad=n.gradient(before['theta'][winner],stream.z[t],stream.y[t],n.activation_mask('homogeneous',False,winner));grad*=min(1,SHORT.clip_norm/np.linalg.norm(grad))
    np.testing.assert_allclose(state['theta'][winner],before['theta'][winner]-SHORT.lr*grad,rtol=0,atol=1e-15)
    snapshot=copy.deepcopy(state);ctx['candidates'][other][:]=999;equal(state,snapshot)

@pytest.mark.parametrize('changed',[False,True])
def test_complete_rollout_prefix_and_resource_counts(changed):
    stream,prefix=fixture(changed);original=copy.deepcopy(prefix);state,tr,events=p.simulate(stream,4801,prefix,SHORT,size=8)
    equal(prefix[0],original[0]);equal(prefix[1],original[1]);assert prefix[2]==original[2]
    assert state['t']==stream.T and state['counts'].sum()==stream.T and all(np.isfinite(x).all() for x in tr.values())
    for k in prefix[1]:np.testing.assert_array_equal(tr[k][:SHORT.block],prefix[1][k][:SHORT.block])
    assert tr['privileged_examples'].sum()==29*SHORT.block*8 and tr['native_costs'][:,2].sum()==SHORT.block+2*(stream.T-SHORT.block)
    assert tr['candidate_commit_error'].max()==0 and tr['native_costs'][SHORT.block:,8].sum()==0
    np.testing.assert_array_equal(state['loga'],prefix[0]['loga']);np.testing.assert_array_equal(state['owner'],prefix[0]['owner'])
    for s in range(4):
        yy=np.concatenate([stream.qy[t] for t,r in enumerate(stream.regimes) if r==s])[-32:]
        np.testing.assert_array_equal(state['mem_y'][s,:len(yy)],yy)

def test_observer_independence():
    stream,prefix=fixture(True);a=p.simulate(stream,4801,prefix,SHORT,size=8);b=p.simulate(stream,4801,prefix,SHORT,size=8,diagnostics=False);equal(a[0],b[0])
    for k in ('loss','winner_id','server_id','estimated_utility','assessment_digest','ema','loga'):np.testing.assert_array_equal(a[1][k],b[1][k])

def test_resume_exact_and_wrong_identity_rejected(tmp_path):
    stream,prefix=fixture(True);a=p.simulate(stream,4801,prefix,SHORT,size=8);path=tmp_path/'checkpoint.npz';p.simulate(stream,4801,prefix,SHORT,size=8,checkpoint=path,stop_at=7);b=p.simulate(stream,4801,prefix,SHORT,size=8,checkpoint=path)
    equal(a[0],b[0]);assert a[2]==b[2]
    for k in a[1]:
        if not k.endswith('_cpu'):np.testing.assert_array_equal(a[1][k],b[1][k])
    with pytest.raises(ValueError):p.simulate(stream,4802,prefix,SHORT,size=8,checkpoint=path)

def test_identity_permutation():
    stream,prefix=fixture(True);other,pp=fixture(True,True);a=p.simulate(stream,4801,prefix,SHORT,size=8);b=p.simulate(other,4801,pp,SHORT,size=8)
    np.testing.assert_array_equal(a[0]['theta'],b[0]['theta'][::-1])
    for k in ('loss','winner_id','server_id','utility_id','reference_utility_id','practical_utility_id','assessment_digest'):np.testing.assert_array_equal(a[1][k],b[1][k])

def test_all_negative_mandatory_update(monkeypatch):
    stream,prefix=fixture();state=copy.deepcopy(prefix[0]);t=SHORT.block;r=1;data=p.FreshAssessments(stream,8).at(t,r,state['seen']>0)
    def negative(before,after,r,seen):return np.array([-.2,-.1]),np.array([.1,.1]),np.array([-.3,-.2]),np.zeros((2,4)),np.zeros(2)
    monkeypatch.setattr(c,'objective',negative);v,_=p.step(state,r,stream.z[t],stream.y[t],stream.qz[t],stream.qy[t],data,SHORT,.3,.3)
    assert v['all_negative']==1 and v['winner_id']==1 and state['counts'].sum()==SHORT.block+1

def test_serving_uses_old_ema_and_original_training_losses():
    stream,prefix=fixture();a=copy.deepcopy(prefix[0]);b=copy.deepcopy(a);t=SHORT.block;r=1;data=p.FreshAssessments(stream,8).at(t,r,a['seen']>0);other={s:(z,y+10) for s,(z,y) in data.items()}
    x,_=p.step(a,r,stream.z[t],stream.y[t],stream.qz[t],stream.qy[t],data,SHORT,.2,.2);y,_=p.step(b,r,stream.z[t],stream.y[t],stream.qz[t],stream.qy[t],other,SHORT,.2,.2)
    assert x['server_id']==y['server_id'] and x['loss']==y['loss'];np.testing.assert_array_equal(a['ema'],b['ema']);np.testing.assert_array_equal(a['mem_y'],b['mem_y'])

def test_finite_population_objective_and_shared_samples():
    stream,prefix=fixture();state=copy.deepcopy(prefix[0]);t=SHORT.block;data=p.FreshAssessments(stream,256).at(t,1,state['seen']>0)
    v,_=p.step(state,1,stream.z[t],stream.y[t],stream.qz[t],stream.qy[t],data,SHORT,.1,.1)
    g,d,u,delta,transfer=c.objective(v['assessment_before'],v['assessment_after'],1,prefix[0]['seen']>0)
    for k,x in [('gain',g),('damage',d),('utility',u),('delta',delta),('transfer',transfer)]:np.testing.assert_array_equal(v['estimated_'+k],x)
    assert v['winner_id']==n.choose(u,state['ids'],.1,True)
