"""Independent numerical, causal, state, selector and replay checks before fitting."""
import copy,hashlib,itertools,json,pickle,time,tracemalloc
from pathlib import Path
import numpy as np
import torch
from model import Head,ce,normalize,correlations,D,K
from learner import Learner,RECORD
ROOT=Path(__file__).resolve().parent
MATRIX=json.loads((ROOT.parent/'adaptive_modular_gause_stage9a/configs/matrix.json').read_text())['configurations']


def torch_loss(head,z,y,path,mask=None,stored=None):
    theta=torch.tensor(head.theta,dtype=torch.float64,requires_grad=True)
    x=torch.tensor(z,dtype=torch.float64)
    if head.arch=='linear':out=x@theta[:D*K].reshape(D,K)+theta[D*K:]
    else:
        h=sum(head.widths);w=theta[:h*D].reshape(h,D);b=theta[h*D:h*(D+1)];v=theta[h*(D+1):].reshape(h,K)
        ids=np.concatenate([head.units[j] for j in head.paths[path]])
        out=(torch.tanh(x@w[ids].T+b[ids])@v[ids])*float(head.gain)
    if stored is not None:loss=((out-torch.tensor(stored,dtype=torch.float64))**2).mean()
    else:
        if mask is not None:out=out.masked_fill(~torch.tensor(mask)[None,:],-float('inf'))
        loss=torch.nn.functional.cross_entropy(out,torch.tensor(y,dtype=torch.long))
    loss.backward()
    return float(loss.detach()),theta.grad.numpy()


def independent_map(ema,owner,observed,policy):
    ids=np.flatnonzero(observed);k=len(ids);best=None;ties=[];feasible=0
    for values in itertools.product(range(2),repeat=k):
        n=sum(values)
        if policy=='B' and abs(2*n-k)>1:continue
        if policy=='E' and k>1 and n in (0,k):continue
        feasible+=1
        objective=sum(float(ema[c,r]) for c,r in zip(ids,values))/k+.1*sum(int(r!=owner[c]) for c,r in zip(ids,values))/k
        if best is None or objective<best:best=objective;ties=[values]
        elif objective==best:ties.append(values)
    old=tuple(owner[ids]);chosen=old if old in ties else min(ties)
    return np.array(chosen),feasible


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    rng=np.random.default_rng(901119);checks=[];details={};started=time.process_time()
    def passed(name):checks.append(name);print('PASS '+name,flush=True)
    features=rng.normal(size=(16,2048)).astype(np.float32);z=normalize(features,np.zeros(16,int));y=np.arange(16)%11
    for config in MATRIX:
        h=Head(config['architecture'],901201)
        assert h.theta.dtype==np.float32 and h.theta.size==config['parameters']
        assert Learner(config,901201,901202,.03).bytes()['manager']<=2097152
    assert RECORD.itemsize==8256 and 120*RECORD.itemsize==990720
    passed('all_17_parameter_and_persistent_byte_contracts')
    a,b,c,h=[Head(x,901201) for x in ['A','B','C','H']]
    outa=a.forward(z)[2];outb=b.forward(z)[2];outc=c.forward(z)[2]
    np.testing.assert_allclose(outb[0],outc[0],rtol=3e-6,atol=1e-6)
    np.testing.assert_allclose(outa[0],(outb[0]+outb[1])/np.sqrt(2),rtol=3e-6,atol=1e-6)
    passed('coupled_master_initialization_composition')
    grad_errors=[]
    for arch in ['A','B','C','E','F','H','linear']:
        head=Head(arch,901201)
        for n in [1,7,16]:
            hidden,modules,paths=head.forward(z[:n])
            for path in range(len(head.paths)):
                losses,d=ce(paths[path],y[:n]);g=head.gradient(z[:n],hidden,d,path)
                value,ref=torch_loss(head,z[:n],y[:n],path)
                assert abs(float(losses.mean())-value)<3e-6
                error=float(np.max(np.abs(g-ref)));grad_errors.append(error)
                np.testing.assert_allclose(g,ref,rtol=5e-4,atol=2e-6)
                norms=head.block_norms(g)
                assert all(norms[j]==0 for j in range(len(norms)) if j not in head.paths[path])
    details['maximum_gradient_error']=max(grad_errors)
    passed('complete_path_and_linear_gradients_independent_torch_short_batches')
    head=Head('C',901201);hidden,_,paths=head.forward(z[:7]);_,d=ce(paths[0],y[:7]);g=head.gradient(z[:7],hidden,d,0,eligible=(0,2))
    ref=head.gradient(z[:7],hidden,d,0);head.mask_blocks(ref,(0,2));assert np.array_equal(g,ref)
    passed('historical_complete_path_gradient_restricted_to_current_eligible_blocks')
    # A second derivative check, finite differences rather than the autograd formula.
    head=Head('C',901201);hidden,_,paths=head.forward(z[:7]);_,d=ce(paths[0],y[:7]);g=head.gradient(z[:7],hidden,d,0)
    for j in rng.choice(np.flatnonzero(np.abs(g)>1e-3),20,replace=False):
        old=head.theta[j].copy();eps=np.float32(.002)
        head.theta[j]=old+eps;p=float(ce(head.forward(z[:7])[2][0],y[:7])[0].mean())
        head.theta[j]=old-eps;m=float(ce(head.forward(z[:7])[2][0],y[:7])[0].mean());head.theta[j]=old
        assert abs((p-m)/(2*float(eps))-float(g[j]))<3e-4
    passed('finite_difference_composed_gradient')
    for arch in ['B','E']:
        config=next(x for x in MATRIX if x['id']==arch+'_sgd');learner=Learner(config,901201,901202,.03);learner.step=33
        for k in range(1,11):
            learner.observed[:]=False;learner.observed[:k]=True
            for equal in [False,True]:
                learner.ema[:]=1 if equal else rng.uniform(.3,4,learner.ema.shape)
                learner.owner[:]=rng.integers(0,2,10)
                expected,count=independent_map(learner.ema,learner.owner,learner.observed,arch)
                before=learner.work.copy();learner.select(k-1)
                assert np.array_equal(learner.owner[:k],expected)
                assert learner.work['assignment_maps_enumerated']-before['assignment_maps_enumerated']==2**k
                assert learner.work['assignment_maps_feasible']-before['assignment_maps_feasible']==count
                if k==10:assert count==(252 if arch=='B' else 1022)
    passed('B_E_independent_exhaustive_parity_all_context_cardinalities_and_ties')
    head=Head('A',901201);hidden,_,paths=head.forward(z)
    for labels in [np.array([0,3,0,3]),np.array([2,2]),np.arange(11),np.array([9,1,9])]:
        n=len(labels);mask=np.isin(np.arange(11),labels);loss,d=ce(paths[0,:n],labels,mask)
        value,ref=torch_loss(head,z[:n],labels,0,mask)
        g=head.gradient(z[:n],hidden[:n],d,0)
        np.testing.assert_allclose(g,ref,rtol=5e-4,atol=2e-6)
        assert np.all(d[:,~mask]==0)
        if len(set(labels))==1:assert np.count_nonzero(g)==0
    passed('ACE_recurring_subset_singleton_allclass_and_unseen_lower_label_masks')
    # Scalar PVBF reference without vectorized normalization or implementation calls.
    start=np.array([0.,1.,-2.,3.],np.float32);end=np.array([.1,1.4,-1.8,3.8],np.float32);previous=np.array([.7,1.3,.8,.5],np.float32)
    result,denoms=correlations(end,start,previous)
    delta=[abs(float(np.float32(e-s))) for e,s in zip(end,start)];rel=[x/(sum(delta)/4) for x in delta]
    expected=[max(float(old),.5+1.5*(v-min(rel))/(max(rel)-min(rel))) for old,v in zip(previous,rel)]
    np.testing.assert_allclose(result,expected,rtol=1e-6)
    for bad in [start,start+np.float32(1)]:
        try:correlations(bad,start,previous)
        except ArithmeticError:pass
        else:raise AssertionError('undefined PVBF denominator did not stop')
    passed('PVBF_equations_independent_scalar_fixture_and_undefined_denominator_stop')
    # End-to-end external objectives against autograd on identical buffered records.
    for rule in ['ER','DER++','ER-ACE','PVBF-D','linear-ER']:
        config=next(x for x in MATRIX if x['id']==rule);learner=Learner(config,901201,901202,.03)
        f=features[:7];labels=y[:7];ids=np.arange(7)+100
        pred,_=learner.predict(f,0);old=learner.head.theta.copy();learner.learn(f,labels,ids)
        assert np.array_equal(learner.buffer['logits'][:7],pred)
        pred,_=learner.predict(f,0);before=copy.deepcopy(learner);theta=learner.head.theta.copy()
        incmask=np.isin(np.arange(11),labels) if rule in ('ER-ACE','PVBF-D') else None
        _,expected=torch_loss(learner.head,normalize(f,np.zeros(7,int)),labels,0,incmask)
        if rule=='DER++':
            rows1=before.draw(8);rows2=before.draw(8)
            _,gm=torch_loss(before.head,normalize(rows1['feature'],rows1['context']),rows1['label'],0,stored=rows1['logits'])
            _,gc=torch_loss(before.head,normalize(rows2['feature'],rows2['context']),rows2['label'],0)
            expected+=.1*gm+.5*gc
        else:
            rows=before.draw(16);_,gr=torch_loss(before.head,normalize(rows['feature'],rows['context']),rows['label'],0)
            expected=(expected+gr)*(.5 if rule in ('ER','linear-ER') else 1)
        norm=np.linalg.norm(expected)
        if norm>10:expected*=10/norm
        record=learner.learn(f,labels,ids+10)
        np.testing.assert_allclose(learner.head.theta,theta-.03*expected,rtol=2e-5,atol=2e-7)
        assert len(record['replay_ids'])<=16
    passed('all_external_loss_gradients_first_episode_replay_and_preupdate_logits')
    # Full-round parity/causality/continuation and actual Python/NumPy scratch measurement.
    peaks={};reservoir_tapes=[]
    for config in MATRIX:
        learner=Learner(config,901201,901202,.03);tape=[];peak=0
        tracemalloc.start()
        for step in range(40):
            n=7 if step%9==0 else 16;context=(step//10)%3
            f=features[:n];labels=y[:n];ids=np.arange(n)+1000+step*16
            baseline=tracemalloc.get_traced_memory()[0];tracemalloc.reset_peak()
            pred,route=learner.predict(f,context)
            # Changing labels after prediction cannot change a served prediction.
            fixed=pred.copy();record=learner.learn(f,labels,ids);assert np.array_equal(pred,fixed)
            used=tracemalloc.get_traced_memory()[1]-baseline+f.nbytes
            peak=max(peak,used)
            assert all(j<1000+step*16 for j in record['replay_ids'])
            tape.append(record['insertions'])
            if learner.core and step<32:assert record['learning']==0
            if step==20:restored=pickle.loads(pickle.dumps(learner,protocol=5))
            elif step>20:
                other_pred,other_route=restored.predict(f,context);other=restored.learn(f,labels,ids)
                assert np.array_equal(pred,other_pred) and route==other_route and record==other
                assert np.array_equal(learner.head.theta,restored.head.theta) and np.array_equal(learner.buffer,restored.buffer)
        tracemalloc.stop();peaks[config['id']]=peak
        assert peak<=8388608,peaks
        reservoir_tapes.append(tape)
    assert all(t==reservoir_tapes[0] for t in reservoir_tapes)
    details['scratch_peak_bytes']=peaks
    passed('all_17_checkpoint_continuations_causal_prefix_zero_inactive_and_measured_scratch')
    passed('common_reservoir_replacement_tape_and_replay_access_bounds')
    # A-GEM algebra including float32 projection followed by clipping.
    for _ in range(100):
        g=rng.normal(size=100).astype(np.float32);r=rng.normal(size=100).astype(np.float32)
        dot=float(g.astype(float)@r.astype(float));den=float(r.astype(float)@r.astype(float))
        projected=g-np.float32(dot/den)*r if dot<0 else g
        assert float(projected.astype(float)@r.astype(float))>=-1e-4
    passed('AGEM_projection_sampled_compatibility_not_distribution_retention_claim')
    result=dict(passed=True,checks=checks,details=details,process_cpu_seconds=time.process_time()-started,
                baseline_adapter_document_sha256=hashlib.sha256((ROOT/'BASELINE_ADAPTERS.md').read_bytes()).hexdigest())
    (ROOT/'verification/learners.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='details'}),flush=True)

if __name__=='__main__':main()
