"""Actual scalar modular architectures; complete-path residuals and block gradients."""
import numpy as np
from research.neural_pilot import core as legacy
from .common import CFG
from research.adaptive_modular_gause_stage7a_execution import model as previous
from research.adaptive_modular_gause_stage5a.environment import rng
SPECS=CFG['architectures']
WIDTHS={a:tuple(s['widths']) for a,s in SPECS.items()}
ROUTES={**previous.ROUTES,'H':previous.ROUTES['C'],'G':previous.ROUTES['C']}
SLICES={a:tuple(slice(14*sum(w[:i]),14*sum(w[:i+1])) for i in range(len(w))) for a,w in WIDTHS.items()}
PARAMETERS={a:s['expert_parameters']+s['router_parameters'] for a,s in SPECS.items()}
MASKS={h:np.zeros(h,dtype=bool) for h in (7,8,16,32)}
PAIR_IDS=np.full((4,4),-1,dtype=int)
for r,(i,j) in enumerate(ROUTES['G']):PAIR_IDS[i,j]=r
def gain(arch):return 1/np.sqrt(2.) if arch=='A' else 1.
def initialize(seed,arch):
    if arch not in ('H','G'):return previous.initialize(seed,arch)
    base=previous.initialize(seed,'C');out=[]
    for j in range(4):
        w,b,v=legacy.unpack(base[j*112:(j+1)*112])
        out.append(np.concatenate([w[:7].ravel(),b[:7],v[:7]*np.sqrt(8/7)]))
    expert=np.concatenate(out)
    if arch=='H':return expert
    wg=rng(seed,8710,0).normal(size=(4,12))*(.01/np.sqrt(12));wg-=wg.mean(axis=0)
    return np.r_[expert,wg.ravel(),np.zeros(4)]
def module(theta,arch,identity,z,cache=False):
    return legacy.forward(theta[SLICES[arch][identity]],z,MASKS[WIDTHS[arch][identity]],cache)
def path(theta,arch,z,route,cache=False):
    if arch=='G':return routed(theta,z,forced=route,cache=cache)
    modules=ROUTES[arch][route];caches=[];pred=None
    for identity in modules:
        value,saved=module(theta,arch,identity,z,True)
        pred=value if pred is None else pred+value;caches.append(saved)
    if arch=='A':pred=pred*gain(arch)
    return (pred,caches) if cache else pred

def all_paths(theta,arch,z):
    if arch=='G':return clamped_paths(theta,z)
    outputs=[module(theta,arch,j,z) for j in range(len(WIDTHS[arch]))]
    results=[]
    for route in ROUTES[arch]:
        value=outputs[route[0]]
        for j in route[1:]:value=value+outputs[j]
        if arch=='A':value=value*gain(arch)
        results.append(value)
    return np.column_stack(results)

def gradient(theta,arch,z,y,route,active=None):
    """Return compact gradients in active-module order, including zero nonoverlap blocks."""
    if arch=='G':return routed_gradient(theta,z,y,active=active,forced=route)
    members=ROUTES[arch][route];active=members if active is None else tuple(active)
    if len(members)==1 and active==members and arch in ('B','E','F'):
        j=members[0]
        return legacy.gradient(theta[SLICES[arch][j]],z,y,MASKS[16])
    pred,caches=path(theta,arch,z,route,True);error=pred-y;out=[];c=gain(arch)
    for j in active:
        h=WIDTHS[arch][j]
        if j not in members:out.append(np.zeros(14*h));continue
        zz,a,hidden,v=caches[members.index(j)]
        derivative=1-hidden**2
        delta=(2/len(y))*error[:,None]*v[None,:]*derivative
        dv=hidden.T@((2/len(y))*error)
        if c!=1.:delta*=c;dv*=c
        out.append(np.concatenate([(delta.T@zz).ravel(),delta.sum(axis=0),dv]))
    return np.concatenate(out)

def expand(vector,arch,active):
    if arch=='G':
        assert len(vector)==444
        return vector.copy()
    out=np.zeros(PARAMETERS[arch]);start=0
    for j in active:
        n=14*WIDTHS[arch][j];out[SLICES[arch][j]]=vector[start:start+n];start+=n
    assert start==len(vector)
    return out

def commit(theta,arch,active,update,rate=.03):
    if arch=='G':
        changed=[]
        for j in active:
            sl=SLICES[arch][j];before=theta[sl].copy();theta[sl]-=rate*update[sl]
            if not np.array_equal(before,theta[sl]):changed.append(j)
        theta[392:]-=rate*update[392:]
        return changed
    start=0;changed=[]
    for j in active:
        n=14*WIDTHS[arch][j];before=theta[SLICES[arch][j]].copy()
        theta[SLICES[arch][j]]-=rate*update[start:start+n];start+=n
        if not np.array_equal(before,theta[SLICES[arch][j]]):changed.append(j)
    assert start==len(update)
    return changed

# G uses actual per-example dispatch. Counters are transient return/observer state.
def bump(work,key,n,prefix=''):
    if work is not None:work[prefix+key]=work.get(prefix+key,0)+int(n)

def logits(theta,z,work=None,prefix=''):
    result=z@theta[392:440].reshape(4,12).T+theta[440:444]
    if not np.isfinite(result).all():raise ValueError('Nonfinite router scores')
    for key,n in [('gate_forward_examples',len(z)),('logit_values',4*len(z)),('gate_affine_multiplies',48*len(z)),('gate_affine_additions',48*len(z))]:bump(work,key,n,prefix)
    return result

def select_pair(scores,work=None,prefix=''):
    # Five-comparator sorting network, descending score then ascending ID.
    values=scores.copy();ids=np.broadcast_to(np.arange(4),(len(scores),4)).copy()
    for a,b in ((0,1),(2,3),(0,2),(1,3),(1,2)):
        swap=(values[:,b]>values[:,a])|((values[:,b]==values[:,a])&(ids[:,b]<ids[:,a]))
        va=values[:,a].copy();ia=ids[:,a].copy()
        values[:,a]=np.where(swap,values[:,b],va);values[:,b]=np.where(swap,va,values[:,b])
        ids[:,a]=np.where(swap,ids[:,b],ia);ids[:,b]=np.where(swap,ia,ids[:,b])
    members=np.sort(ids[:,:2],axis=1)
    for key,n in [('top2_examples',len(scores)),('rank_comparators',5*len(scores)),('rank_score_comparisons',10*len(scores)),('rank_id_comparisons',5*len(scores))]:bump(work,key,n,prefix)
    return members

def pair_softmax(scores,members,work=None,prefix=''):
    selected=np.take_along_axis(scores,members,axis=1);selected-=selected.max(axis=1,keepdims=True)
    values=np.exp(selected);values/=values.sum(axis=1,keepdims=True)
    bump(work,'selected_softmax_examples',len(scores),prefix)
    return values

def route(theta,z,forced=None,work=None,prefix=''):
    scores=logits(theta,z,work,prefix)
    members=select_pair(scores,work,prefix) if forced is None else np.broadcast_to(np.asarray(ROUTES['G'][forced]),(len(z),2))
    probabilities=pair_softmax(scores,members,work,prefix)
    return scores,members,probabilities,PAIR_IDS[members[:,0],members[:,1]]

def sparse_values(theta,z,members,work=None,prefix='',cache=False):
    values=np.empty((len(z),2));caches=[]
    for j in range(4):
        rows,slots=np.nonzero(members==j)
        if not len(rows):continue
        value,saved=module(theta,'G',j,z[rows],True);values[rows,slots]=value
        bump(work,'expert_forward_unit_examples',7*len(rows),prefix);bump(work,'expert_forward_calls',1,prefix)
        bump(work,'dispatch_example_modules',len(rows),prefix)
        if cache:caches.append((j,rows,slots,saved))
    return values,caches

def routed(theta,z,forced=None,gate=None,work=None,prefix='',cache=False):
    gate=route(theta,z,forced,work,prefix) if gate is None else gate
    values,caches=sparse_values(theta,z,gate[1],work,prefix,cache)
    pred=2*(gate[2][:,0]*values[:,0]+gate[2][:,1]*values[:,1])
    bump(work,'weighted_composition_examples',len(z),prefix)
    return (pred,(gate,values,caches)) if cache else pred

def routed_gradient(theta,z,y,active=None,forced=None,gate=None,work=None,prefix=''):
    pred,(gate,values,caches)=routed(theta,z,forced,gate,work,prefix,True)
    active=tuple(range(4)) if active is None else tuple(active)
    error=pred-y;out=np.zeros(444);n=len(y)
    for j,rows,slots,saved in caches:
        if j not in active:continue
        zz,aa,hidden,v=saved
        factor=(4/n)*error[rows]*gate[2][rows,slots]
        delta=factor[:,None]*v[None,:]*(1-hidden**2)
        out[SLICES['G'][j]]=np.concatenate([(delta.T@zz).ravel(),delta.sum(axis=0),hidden.T@factor])
        bump(work,'expert_backward_unit_examples',7*len(rows),prefix);bump(work,'expert_backward_calls',1,prefix)
    # Cached pre-feedback probabilities retain their analytic derivative here.
    ds=(2/n)*error[:,None]*gate[2]*(2*values-pred[:,None])
    dense=np.zeros((n,4));np.put_along_axis(dense,gate[1],ds,axis=1)
    out[392:440]=(dense.T@z).ravel();out[440:444]=dense.sum(axis=0)
    bump(work,'gate_backward_examples',n,prefix);bump(work,'gate_gradient_outer_products',2*n,prefix)
    return out

def clamped_paths(theta,z,outputs=None,scores=None,work=None,prefix='',unweighted=False):
    if outputs is None:
        outputs=np.column_stack([module(theta,'G',j,z) for j in range(4)])
        bump(work,'expert_forward_unit_examples',28*len(z),prefix);bump(work,'expert_forward_calls',4,prefix)
    if unweighted:return np.column_stack([outputs[:,i]+outputs[:,j] for i,j in ROUTES['G']])
    scores=logits(theta,z,work,prefix) if scores is None else scores
    values=[]
    for pair in ROUTES['G']:
        members=np.broadcast_to(np.asarray(pair),(len(z),2));p=pair_softmax(scores,members,work,prefix)
        values.append(2*(p[:,0]*outputs[:,pair[0]]+p[:,1]*outputs[:,pair[1]]))
    bump(work,'clamped_pair_examples',6*len(z),prefix);bump(work,'weighted_composition_examples',6*len(z),prefix)
    return np.column_stack(values)
