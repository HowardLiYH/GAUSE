"""Actual scalar modular architectures; complete-path residuals and block gradients."""
import numpy as np
from research.neural_pilot import core as legacy
from .common import CFG
SPECS=CFG['architectures']
WIDTHS={a:tuple(s['widths']) for a,s in SPECS.items()}
ROUTES={a:tuple(tuple(r) for r in s['routes']) for a,s in SPECS.items()}
SLICES={a:tuple(slice(14*sum(w[:i]),14*sum(w[:i+1])) for i in range(len(w))) for a,w in WIDTHS.items()}
MASKS={h:np.zeros(h,dtype=bool) for h in (8,16,32)}
def gain(arch):return 1/np.sqrt(2.) if arch=='A' else 1.
def initialize(seed,arch):
    pool=[legacy.unpack(legacy.initialize(seed,'homogeneous',identity=i)) for i in (0,1)]
    if arch in ('B','E','F'):return np.concatenate([np.concatenate([w.ravel(),b,v]) for w,b,v in pool])
    W=np.concatenate([x[0] for x in pool]);b=np.concatenate([x[1] for x in pool]);v=np.concatenate([x[2] for x in pool])
    out=[];start=0
    for h in WIDTHS[arch]:
        out.append(np.concatenate([W[start:start+h].ravel(),b[start:start+h],v[start:start+h]]));start+=h
    return np.concatenate(out)
def module(theta,arch,identity,z,cache=False):
    return legacy.forward(theta[SLICES[arch][identity]],z,MASKS[WIDTHS[arch][identity]],cache)
def path(theta,arch,z,route,cache=False):
    modules=ROUTES[arch][route];caches=[];pred=None
    for identity in modules:
        value,saved=module(theta,arch,identity,z,True)
        pred=value if pred is None else pred+value;caches.append(saved)
    if arch=='A':pred=pred*gain(arch)
    return (pred,caches) if cache else pred

def all_paths(theta,arch,z):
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
    out=np.zeros(448);start=0
    for j in active:
        n=14*WIDTHS[arch][j];out[SLICES[arch][j]]=vector[start:start+n];start+=n
    assert start==len(vector)
    return out

def commit(theta,arch,active,update,rate=.03):
    start=0;changed=[]
    for j in active:
        n=14*WIDTHS[arch][j];before=theta[SLICES[arch][j]].copy()
        theta[SLICES[arch][j]]-=rate*update[start:start+n];start+=n
        if not np.array_equal(before,theta[SLICES[arch][j]]):changed.append(j)
    assert start==len(update)
    return changed
