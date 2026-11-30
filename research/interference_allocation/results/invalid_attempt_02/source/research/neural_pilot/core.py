"""CPU NumPy neural allocation study. No evaluation data enters allocation or SGD."""
from __future__ import annotations
import hashlib
import itertools
import json
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
from mechlab.engine import _logsumexp, upstream_eta
from research.linear_pilot.core import digest, rng

VERSION = "neural_allocation_v1"
ARMS = ("fixed", "selected_fixed", "competence", "v4_derived", "matching", "monolith")
MAPS = tuple(tuple(0 if r in pair else 1 for r in range(4)) for pair in itertools.combinations(range(4), 2))
FIRST_FIT = (0, 1, 0, 1)
SCHEDULE = (0, 1, 2, 3, 0, 1, 2, 3, 0)
CHECKPOINTS = (0, 1, 5, 20, 50, 100)

@dataclass(frozen=True)
class Config:
    block: int = 100
    batch: int = 16
    eval_size: int = 256
    diag_size: int = 32
    noise: float = .1
    lr: float = .03
    ema_rate: float = .2
    loss_scale: float = 1.01
    eta: float = upstream_eta(4)
    lam: float = .5
    switch_cost: float = .1
    fixed_map: tuple = FIRST_FIT
    clip_norm: float = 10.

def unpack(theta):
    h = theta.size // 14
    return theta[:12*h].reshape(h,12), theta[12*h:13*h], theta[13*h:]

def activation_mask(architecture, mono=False, identity=0):
    if mono:
        return np.array([False]*16 + [architecture == "heterogeneous"]*16)
    return np.full(16, architecture == "heterogeneous" and identity == 1)

def initialize(seed, architecture, mono=False, identity=0):
    mask = activation_mask(architecture, mono, identity); h = len(mask)
    random = rng(seed, 100 + identity + (50 if mono else 0))
    W = random.normal(size=(h,12)) * np.where(mask, np.sqrt(2/12), np.sqrt(2/(12+h)))[:,None]
    b = np.zeros(h); v = random.normal(size=h) / np.sqrt(h)
    return np.concatenate([W.ravel(),b,v])

def forward(theta, z, mask, cache=False):
    W,b,v = unpack(theta)
    a = z @ W.T + b
    hidden = np.tanh(a)
    hidden[:,mask] = np.maximum(a[:,mask],0)
    pred = hidden @ v
    return (pred,(z,a,hidden,v)) if cache else pred

def gradient(theta, z, y, mask, saved=None):
    pred, cache = forward(theta,z,mask,True) if saved is None else saved
    z,a,hidden,v = cache
    error = pred-y
    d = 1-hidden**2
    d[:,mask] = a[:,mask] > 0
    delta = (2/len(y))*error[:,None]*v[None,:]*d
    return np.concatenate([(delta.T @ z).ravel(),delta.sum(axis=0),hidden.T @ ((2/len(y))*error)])

def normalized_target(x, direction, family):
    u=x @ direction
    if family == 0:
        return np.sin(1.5*u)/np.sqrt((1-np.exp(-4.5))/2)
    return (np.abs(u)-np.sqrt(2/np.pi))/np.sqrt(1-2/np.pi)

def with_label(x, r):
    z=np.zeros((len(x),12)); z[:,:8]=x; z[:,8+r]=1
    return z

class Stream:
    def __init__(self, seed, changed, cfg=Config()):
        self.seed,self.changed,self.cfg=seed,changed,cfg
        self.T=len(SCHEDULE)*cfg.block
        random=rng(seed,200)
        base=random.normal(size=(2,8)); base/=np.linalg.norm(base,axis=1,keepdims=True)
        self.family=random.permutation([0,0,1,1])
        directions=[]
        for r in range(4):
            u=random.normal(size=8); v=base[self.family[r]]
            u-=v*(u@v);u/=np.linalg.norm(u)
            directions.append(np.cos(.25)*v+np.sin(.25)*u)
        v=random.normal(size=8);v-=directions[0]*(v@directions[0]);v/=np.linalg.norm(v)
        self.directions=np.array(directions+[v])
        self.target_family=np.r_[self.family,self.family[0]]
        self.regimes=np.repeat(SCHEDULE,cfg.block)
        self.z=np.empty((self.T,cfg.batch,12));self.y=np.empty((self.T,cfg.batch))
        self.qz=np.empty_like(self.z);self.qy=np.empty_like(self.y)
        xs=rng(seed,201).normal(size=(self.T,cfg.batch,8));eps=cfg.noise*rng(seed,202).normal(size=self.y.shape)
        qxs=rng(seed,203).normal(size=xs.shape);qeps=cfg.noise*rng(seed,204).normal(size=self.y.shape)
        for t,r in enumerate(self.regimes):
            target=4 if changed and t>=4*cfg.block and r==0 else r
            self.z[t]=with_label(xs[t],r); self.qz[t]=with_label(qxs[t],r)
            self.y[t]=normalized_target(xs[t],self.directions[target],self.target_family[target])+eps[t]
            self.qy[t]=normalized_target(qxs[t],self.directions[target],self.target_family[target])+qeps[t]
        self.ez=[];self.ey=[];self.dz=[];self.dy=[]
        for target in range(5):
            r=target if target<4 else 0
            x=rng(seed,210+target).normal(size=(cfg.eval_size,8))
            dx=rng(seed,220+target).normal(size=(cfg.diag_size,8))
            self.ez.append(with_label(x,r)); self.dz.append(with_label(dx,r))
            self.ey.append(normalized_target(x,self.directions[target],self.target_family[target])+
                           cfg.noise*rng(seed,230+target).normal(size=cfg.eval_size))
            self.dy.append(normalized_target(dx,self.directions[target],self.target_family[target]))
        self.ez=np.asarray(self.ez);self.ey=np.asarray(self.ey)
        self.dz=np.asarray(self.dz);self.dy=np.asarray(self.dy)
        h=hashlib.sha256()
        for name in ('directions','target_family','regimes','z','y','qz','qy','ez','ey','dz','dy'):
            a=getattr(self,name);h.update(name.encode());h.update(a.tobytes());a.flags.writeable=False
        self.hash=h.hexdigest()

def choose(values, identities, u, maximize=False):
    best=values.max() if maximize else values.min()
    tied=np.flatnonzero(values==best)
    tied=tied[np.argsort(np.asarray(identities)[tied])]
    return int(tied[min(int(u*len(tied)),len(tied)-1)])

def new_state(seed, architecture, arm, cfg, permute=False):
    mono=arm=='monolith';ids=np.array([0]) if mono else np.array([0,1])
    if permute and not mono: ids=ids[::-1]
    theta=np.stack([initialize(seed,architecture,mono,int(i)) for i in ids])
    affinities=.25+.05*rng(seed,240).random((2,4));affinities/=affinities.sum(axis=1,keepdims=True)
    return {'t':0,'theta':theta,'ids':ids,'ema':np.full((2,4),cfg.loss_scale),
            'loga':np.log(affinities[ids] if not mono else affinities),
            'owner':np.array(FIRST_FIT),'counts':np.zeros((2,4),dtype=int),
            'last':np.full(4,-1,dtype=int),'seen':np.zeros(4,dtype=int)}

def masks(state, architecture, arm):
    return [activation_mask(architecture,arm=='monolith',int(i)) for i in state['ids']]

def predictions(state,z,mask_list):
    pairs=[forward(th,z,m,True) for th,m in zip(state['theta'],mask_list)]
    return np.column_stack([p[0] for p in pairs]),pairs

def choose_server(state,r,u):
    n=len(state['ids'])
    return choose(state['ema'][:n,r],state['ids'],u)

def matching_assignment(compat, old_owner, identities, cost):
    rows={int(i):pos for pos,i in enumerate(identities)}
    objectives=[]
    for mapping in MAPS:
        value=np.mean([compat[rows[mapping[r]],r] for r in range(4)])
        value+=cost*np.mean(np.asarray(mapping)!=old_owner)
        objectives.append(value)
    # Stable ties keep the old map, then a fixed identity-based order.
    minimum=min(objectives)
    candidates=[j for j,v in enumerate(objectives) if v==minimum]
    if tuple(old_owner) in MAPS:
        old_index=MAPS.index(tuple(old_owner))
        if old_index in candidates: return np.array(old_owner),np.array(objectives)
    return np.array(MAPS[candidates[0]]),np.array(objectives)

def step(state,r,z,y,qz,qy,architecture,arm,cfg,us,ua):
    mask_list=masks(state,architecture,arm);n=len(state['ids'])
    server=choose_server(state,r,us)  # no current y consulted
    pred,caches=predictions(state,z,mask_list)
    losses=np.mean((pred-y[:,None])**2,axis=0)
    ties=state['ema'][:n,r]==state['ema'][:n,r].min()
    expected_tie_loss=float(losses[ties].mean())
    quality=1/(1+losses/cfg.loss_scale)
    new_ema=state['ema'].copy()
    new_ema[:n,r]=(1-cfg.ema_rate)*state['ema'][:n,r]+cfg.ema_rate*losses
    scores=quality.copy(); switches=0
    if arm=='monolith': winner=0
    elif arm in ('fixed','selected_fixed'):
        mapping=FIRST_FIT if arm=='fixed' else cfg.fixed_map
        state['owner']=np.array(mapping)
        winner=int(np.flatnonzero(state['ids']==mapping[r])[0])
    elif arm=='matching':
        new_owner,_=matching_assignment(new_ema[:n],state['owner'],state['ids'],cfg.switch_cost)
        switches=int(np.sum(new_owner!=state['owner']));state['owner']=new_owner
        winner=int(np.flatnonzero(state['ids']==new_owner[r])[0])
    else:
        if arm=='v4_derived':
            a=np.exp(state['loga'][:n]); scores=quality+cfg.lam*a[:,r]-cfg.lam*(a.max(axis=1)-a[:,r])
        elif arm!='competence': raise ValueError(arm)
        winner=choose(scores,state['ids'],ua,True)
    grad=gradient(state['theta'][winner],z,y,mask_list[winner],caches[winner])
    norm=float(np.linalg.norm(grad));clipped=norm>cfg.clip_norm
    if clipped:grad*=cfg.clip_norm/norm
    before=state['theta'][winner].copy()
    state['theta'][winner]-=cfg.lr*grad
    qloss=float(np.mean((forward(state['theta'][winner],qz,mask_list[winner])-qy)**2))
    qpost=1/(1+qloss/cfg.loss_scale)
    if arm=='v4_derived':
        state['loga'][winner,r]+=cfg.eta*qpost
        state['loga'][winner]-=_logsumexp(state['loga'][winner])
    identity=int(state['ids'][winner]);prior=int(state['last'][r])
    state['last'][r]=identity;state['counts'][winner,r]+=1;state['seen'][r]+=1
    state['ema']=new_ema;state['t']+=1
    return {'loss':float(losses[server]),'all_loss':losses,'winner':winner,'winner_id':identity,
            'server_id':int(state['ids'][server]),'tie_count':int(ties.sum()),'tie_expected_loss':expected_tie_loss,
            'scores':scores,'q_post':qpost,'grad_norm':norm,'clipped':int(clipped),
            'recipient_switch':int(prior>=0 and prior!=identity),'map_switches':switches,
            'before':before,'gradient':grad}

def current_targets(block,changed):
    return [4 if changed and block>=4 else 0,1,2,3]

def dormant_mask(regimes):
    """Previously observed, currently inactive tasks; future tasks are not dormant."""
    seen=np.zeros(4,dtype=bool);out=np.zeros((len(regimes),4),dtype=bool)
    for t,r in enumerate(regimes):
        out[t]=seen;out[t,r]=False;seen[r]=True
    return out

def competence_matrix(state,zs,ys,architecture,arm):
    mask_list=masks(state,architecture,arm)
    return np.array([[np.mean((forward(th,z,m)-y)**2) for z,y in zip(zs,ys)]
                     for th,m in zip(state['theta'],mask_list)])

def evaluate(state,stream,seed,architecture,arm,block,k):
    matrix=competence_matrix(state,stream.ez,stream.ey,architecture,arm)
    us=rng(seed,300+block*101+k).random(4)
    servers=[choose_server(state,r,us[r]) for r in range(4)]
    targets=current_targets(block,stream.changed)
    pair_grad=[]; mask_list=masks(state,architecture,arm)
    for th,m in zip(state['theta'],mask_list):
        gs=np.array([gradient(th,stream.dz[j],stream.dy[j],m) for j in targets])
        norms=np.linalg.norm(gs,axis=1)
        pair_grad.append((gs@gs.T/np.maximum(norms[:,None]*norms[None,:],1e-15)).tolist())
    return {'block':block,'updates':k,'t':state['t'],'regime':SCHEDULE[block],
            'matrix':matrix.tolist(),'targets':targets,'servers':[int(state['ids'][j]) for j in servers],
            'served':[float(matrix[servers[r],targets[r]]) for r in range(4)],
            'gradient_cosines':pair_grad,'theta':state['theta'].tolist(),
            'identities':state['ids'].tolist(),'last_assignment':state['last'].tolist(),
            'declared_map':state['owner'].tolist(),'counts':state['counts'].tolist(),
            'affinity':np.exp(state['loga']).tolist()}

def new_trace(stream):
    T=stream.T
    tr={k:np.zeros(T) for k in ('loss','tie_expected_loss','q_post','grad_norm','clipped','recipient_switch','map_switches','tie_count')}
    tr.update({k:np.zeros(T,dtype=int) for k in ('winner_id','server_id')})
    tr.update({k:np.full((T,2),np.nan) for k in ('all_loss','scores')})
    tr.update({'assignment':np.zeros((T,4),dtype=int),'declared_map':np.zeros((T,4),dtype=int),
               'ema':np.zeros((T,2,4)),'loga':np.zeros((T,2,4)),
               'diagnostic_before':np.full((T,2,5),np.nan),'diagnostic_after':np.full((T,2,5),np.nan),
               'dormant_delta':np.zeros((T,4))})
    return tr

def checkpoint_save(path,state,trace,events,identity):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    meta={'identity':identity,'t':state['t'],'events':events}
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f,metadata=json.dumps(meta),**{'s_'+k:v for k,v in state.items() if k!='t'},
                            **{'tr_'+k:v for k,v in trace.items()})
    temp.replace(path)

def simulate(stream,architecture,arm,seed,cfg=None,*,diagnostics=True,checkpoint=None,identity=None,stop_at=None,permute=False):
    cfg=cfg or stream.cfg
    identity=identity or {'version':VERSION,'stream':stream.hash,'cfg':asdict(cfg),'architecture':architecture,'arm':arm,'seed':seed,'permute':permute}
    identity=json.loads(json.dumps(identity,sort_keys=True))
    if checkpoint and Path(checkpoint).exists():
        with np.load(checkpoint,allow_pickle=False) as z:
            meta=json.loads(str(z['metadata']))
            if meta['identity']!=identity:raise ValueError('checkpoint identity mismatch')
            state={k[2:]:z[k].copy() for k in z.files if k.startswith('s_')};state['t']=meta['t']
            trace={k[3:]:z[k].copy() for k in z.files if k.startswith('tr_')};events=meta['events']
    else:state=new_state(seed,architecture,arm,cfg,permute);trace=new_trace(stream);events=[]
    us=rng(seed,250).random(stream.T);ua=rng(seed,251).random(stream.T)
    end=stream.T if stop_at is None else min(stop_at,stream.T)
    recorded={(e['block'],e['updates']) for e in events};n=len(state['ids'])
    while state['t']<end:
        t=state['t']; block,k=divmod(t,cfg.block);r=int(stream.regimes[t])
        if diagnostics and k==0 and (block,0) not in recorded:
            events.append(evaluate(state,stream,seed,architecture,arm,block,0));recorded.add((block,0))
        if diagnostics:
            before=competence_matrix(state,stream.dz,stream.dy,architecture,arm)
            probe_servers=[choose_server(state,s,us[t]) for s in range(4)]
        v=step(state,r,stream.z[t],stream.y[t],stream.qz[t],stream.qy[t],architecture,arm,cfg,us[t],ua[t])
        for name in ('loss','tie_expected_loss','q_post','grad_norm','clipped','recipient_switch','map_switches','tie_count','winner_id','server_id'):
            trace[name][t]=v[name]
        for name in ('all_loss','scores'):trace[name][t,:n]=v[name]
        trace['assignment'][t]=state['last'];trace['declared_map'][t]=state['owner']
        trace['ema'][t]=state['ema'];trace['loga'][t]=state['loga']
        if diagnostics:
            after=competence_matrix(state,stream.dz,stream.dy,architecture,arm)
            trace['diagnostic_before'][t,:n]=before;trace['diagnostic_after'][t,:n]=after
            ids=current_targets(block,stream.changed)
            # Hold the PRE-update server fixed to isolate a parameter-update effect.
            trace['dormant_delta'][t]=[after[probe_servers[s],ids[s]]-before[probe_servers[s],ids[s]] for s in range(4)]
            if k+1 in CHECKPOINTS or k+1==cfg.block:
                events.append(evaluate(state,stream,seed,architecture,arm,block,k+1))
        if checkpoint and (k+1==cfg.block or state['t']==end):
            checkpoint_save(checkpoint,state,trace,events,identity)
    return state,trace,events
