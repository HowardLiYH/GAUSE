from types import SimpleNamespace
import ast
import pytest
from research.adaptive_modular_gause_stage4a.common import *
from research.adaptive_modular_gause_stage4a.geometry import inspect_snapshot,projected


@pytest.mark.parametrize('loss,category',[
    ([.1,.12],'similar_adequate'),([.1,.4],'unequal_adequate'),([.1,.8],'unique'),
    ([.8,.81],'similar_inadequate'),([.7,1.],'unequal_inadequate')])
def test_similarity_is_not_adequacy(loss,category):assert classify(np.array(loss),1.,.5)==category


def test_past_buffer_cannot_read_future():
    s=old.n.Stream(26001,True,old.CFG);t=401
    z,y,ids=past(s,t,0,24,True)
    assert ids.max()<16*t and len(ids)==24
    copy=SimpleNamespace(regimes=s.regimes,qz=s.qz.copy(),qy=s.qy.copy())
    copy.qz[t:]=np.nan;copy.qy[t:]=np.nan
    z2,y2,i2=past(copy,t,0,24,True)
    np.testing.assert_array_equal(z,z2);np.testing.assert_array_equal(y,y2)
    assert len(set(ids//16))==2  # old and changed-version data coexist briefly


def test_coverage_counterexamples():
    # Removing an individual constraint enlarges an intersection, but changing
    # the A-GEM aggregate can worsen current descent.
    g=np.array([1.,-1.]);a=np.array([1.,0.]);b=np.array([0.,1.])
    both=projected(g,(a+b)/2);removed=projected(g,b)
    assert g@removed<g@both
    # Removing the last constraint can restore an obstructed gradient.
    g=np.array([-1.,0.]);v=projected(g,a)
    assert g@projected(g,None)>g@v


@pytest.mark.parametrize('stage',['stage2','stage3'])
def test_reconstruct_archived_matching_gradients_without_mutation(stage):
    origin,items=runs(stage)
    r=next(r for r in items if r['identity']['system']=='matching' and r['identity']['rule']=='agem')
    state,trace,records,_=load_checkpoint(origin/'runs'/r['run_id']/'checkpoint.npz')
    events=records if isinstance(records,list) else records['evaluations']
    s=old.n.Stream(r['identity']['environment']['seed'],r['identity']['condition']=='changed',old.CFG)
    tape=old.tapes(r['identity']['initialization'],900);original=state['theta'].tobytes()
    for event in snapshots(events):
        if event['t']<900:inspect_snapshot(s,trace,event,tape,32)
    assert state['theta'].tobytes()==original


def test_no_training_entrypoints_in_analysis():
    forbidden={'step','simulate','update_kernel','backward','fit','checkpoint_save'}
    for name in ['common.py','geometry.py','scan.py']:
        tree=ast.parse((HERE/name).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):
                call=node.func
                token=call.attr if isinstance(call,ast.Attribute) else call.id if isinstance(call,ast.Name) else ''
                assert token not in forbidden,(name,token)


def test_ties_are_not_reliable_retrieval():
    assert reliable_server(np.zeros((2,4)),0)==-1
    assert reliable_server(np.array([[.4]*4,[.1]*4]),0)==1
