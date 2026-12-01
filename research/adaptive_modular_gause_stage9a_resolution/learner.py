"""Causal feedback, allocation, bounded reservoir and faithful replay adapters."""
import hashlib
import itertools
import json
import numpy as np
from model import Head,ce,normalize,correlations

# 8192 raw feature bytes + exactly 64 metadata bytes per reserved record.
RECORD=np.dtype([('feature','<f4',(2048,)),('logits','<f4',(11,)),('id','<u8'),('clock','<u4'),('label','u1'),('context','u1'),('route','i1'),('pad','u1',(5,))])
assert RECORD.itemsize==8256

class Learner:
    def __init__(self,config,seed,order,lr):
        self.arch=config['architecture'];self.rule=config['rule'];self.seed=int(seed);self.order=int(order);self.lr=float(lr)
        self.head=Head(self.arch,seed);self.paths=self.head.paths;self.core=self.rule in ('sgd','agem')
        self.buffer=np.zeros(120,dtype=RECORD);self.size=0;self.seen=0;self.step=0
        self.ema=np.full((10,len(self.paths)),np.log(11),np.float32)
        self.observed=np.zeros(10,bool);self.owner=np.zeros(10,np.int8);self.last=np.full(10,-1,np.int8)
        self.history=np.full(50,-1,np.int8);self.history_count=0;self.previous=-1;self.historical=np.full(10,-1,np.int8)
        self.class_seen=np.zeros(11,bool);self.episode=0
        self.reference=self.head.theta.copy() if self.rule=='PVBF-D' else np.zeros(0,np.float32)
        self.correlation=np.zeros_like(self.reference)
        self.retrieval=np.random.default_rng(np.random.SeedSequence([seed,order,9002]))
        self.work={k:0 for k in ['current_forward_examples','current_forward_units','path_scores','current_backward_examples','current_backward_units','replay_accesses','replay_forward_examples','replay_forward_units','replay_backward_examples','replay_backward_units','assignment_maps_enumerated','assignment_maps_feasible','projections','projected','joint_steps','composition_additions','reservoir_insertions']}
        self.pending=None
    def bytes(self):
        # Scalar/RNG/JSON bookkeeping is conservatively charged as serialized bytes plus 4096.
        arrays=[self.buffer,self.ema,self.observed,self.owner,self.last,self.history,self.historical,self.class_seen,self.reference,self.correlation]
        scalar=4096+len(json.dumps(self.retrieval.bit_generator.state).encode())+len(json.dumps(self.work).encode())
        return dict(weights=self.head.theta.nbytes,manager=sum(a.nbytes for a in arrays)+scalar,record_payload=self.buffer.nbytes)
    def serve_route(self,context):
        values=self.ema[context] if self.observed[context] else np.full(len(self.paths),np.float32(np.log(11)),np.float32)
        tied=np.flatnonzero(values==values.min())
        digest=hashlib.sha256(f'stage9a-serving-v1/{self.seed}/{self.step}/{context}'.encode()).digest()
        return int(tied[int.from_bytes(digest[:8],'big')%len(tied)])
    def observe(self,context):
        boundary=None
        if context!=self.previous:
            if self.previous>=0:
                h=self.history[:min(self.history_count,50)];counts=np.bincount(h,minlength=len(self.paths));tied=set(np.flatnonzero(counts==counts.max()))
                self.historical[self.previous]=next(int(x) for x in h[::-1] if x in tied)
                if self.rule=='PVBF-D':
                    self.correlation,boundary=correlations(self.head.theta,self.reference,self.correlation)
                    self.reference[:]=self.head.theta
            self.previous=context;self.history.fill(-1);self.history_count=0;self.episode+=1
        self.observed[context]=True
        return boundary
    def predict(self,features,context):
        if self.pending is not None:raise RuntimeError('Feedback required before next prediction')
        boundary=self.observe(context)
        z=normalize(features,np.full(len(features),context));h,modules,paths=self.head.forward(z)
        r=self.serve_route(context) if self.core else 0
        self.work['current_forward_examples']+=len(z)
        self.work['current_forward_units']+=len(z)*(sum(self.head.widths) if self.head.widths else 0)
        self.work['composition_additions']+=len(z)*sum(len(p)-1 for p in self.paths)
        self.pending=(self.step,context,z,h,paths,r,boundary)
        out=paths[r].copy();out.flags.writeable=False
        return out,r
    def select(self,context):
        if self.step<32 or not self.core:return 0
        if self.arch in ('B','E'):
            ids=np.flatnonzero(self.observed);k=len(ids)
            maps=((np.arange(2**k)[:,None]>>(np.arange(k)[::-1]))&1).astype(np.int8)
            counts=maps.sum(axis=1)
            valid=np.abs(2*counts-k)<=1 if self.arch=='B' else ((counts>0)&(counts<k) if k>1 else np.ones(len(maps),bool))
            self.work['assignment_maps_enumerated']+=len(maps);maps=maps[valid];self.work['assignment_maps_feasible']+=len(maps)
            cost=self.ema[ids[None,:],maps].mean(axis=1,dtype=np.float64)+.1*np.mean(maps!=self.owner[ids],axis=1)
            best=cost.min();tied=np.flatnonzero(cost==best);inc=np.flatnonzero(np.all(maps==self.owner[ids],axis=1))
            j=int(inc[0]) if len(inc) and cost[inc[0]]==best else int(tied[0]);self.owner[ids]=maps[j]
            return int(self.owner[context])
        cost=self.ema[context].astype(np.float64);old=int(self.last[context])
        if old>=0:cost+=.1*(np.arange(len(cost))!=old)
        return old if old>=0 and cost[old]==cost.min() else int(np.argmin(cost))
    def draw(self,limit,eligible=None):
        ids=np.arange(self.size) if eligible is None else np.asarray(eligible,dtype=int)
        pick=self.retrieval.choice(ids,size=min(limit,len(ids)),replace=False) if len(ids) else np.empty(0,int)
        self.work['replay_accesses']+=len(pick)
        return self.buffer[pick].copy()
    def replay_gradient(self,rows,route,eligible=None,mse=False):
        if not len(rows):return np.zeros_like(self.head.theta)
        z=normalize(rows['feature'],rows['context']);h,modules,paths=self.head.forward(z)
        if mse:
            d=(paths[route]-rows['logits'])*np.float32(2/(len(rows)*11))
        else:_,d=ce(paths[route],rows['label'])
        g=self.head.gradient(z,h,d,route,eligible)
        self.work['replay_forward_examples']+=len(z);self.work['replay_forward_units']+=len(z)*sum(self.head.widths)
        self.work['replay_backward_examples']+=len(z)
        active=self.paths[route] if eligible is None else [j for j in self.paths[route] if j in eligible]
        self.work['replay_backward_units']+=len(z)*sum(self.head.widths[j] for j in active) if self.head.widths else 0
        return g
    def learn(self,features,y,ids):
        if self.pending is None:raise RuntimeError('Prediction must precede feedback')
        t,context,z,h,paths,served,boundary=self.pending
        assert t==self.step and len(y)==len(z) and len(y)<=16
        self.pending=None;self.class_seen[y]=True
        losses=np.array([ce(p,y)[0].mean() for p in paths],np.float32)
        self.work['path_scores']+=len(y)*len(paths)
        if self.core:self.ema[context]=np.float32(.8)*self.ema[context]+np.float32(.2)*losses
        r=self.select(context);active=self.paths[r]
        mask=np.isin(np.arange(11),y) if self.rule in ('ER-ACE','PVBF-D') else None
        _,d=ce(paths[r],y,mask);g=self.head.gradient(z,h,d,r)
        self.work['current_backward_examples']+=len(y)
        self.work['current_backward_units']+=len(y)*sum(self.head.widths[j] for j in active) if self.head.widths else 0
        accesses=[];replay_routes=[];projected=False;dot=None
        if self.rule=='agem':
            eligible=[]
            for i in range(self.size):
                c=int(self.buffer[i]['context']);hr=int(self.historical[c])
                if c!=context and hr>=0 and set(self.paths[hr])&set(active):eligible.append(i)
            rows=self.draw(16,eligible)
            if len(rows):
                routes=self.historical[rows['context']];ref=np.zeros_like(g)
                for route in np.unique(routes):
                    subset=rows[routes==route];ref+=np.float32(len(subset)/len(rows))*self.replay_gradient(subset,int(route),active)
                dot=float(np.dot(g.astype(np.float64),ref.astype(np.float64)));den=float(np.dot(ref.astype(np.float64),ref.astype(np.float64)))
                self.work['projections']+=1
                if dot<0 and den>0:g-=np.float32(dot/den)*ref;projected=True;self.work['projected']+=1
                accesses=rows['id'].astype(int).tolist();replay_routes=routes.astype(int).tolist()
        elif self.rule in ('ER','linear-ER','ER-ACE','PVBF-D'):
            rows=self.draw(16)
            if len(rows):
                replay=self.replay_gradient(rows,0)
                g=np.float32(.5)*(g+replay) if self.rule in ('ER','linear-ER') else g+replay
                accesses=rows['id'].astype(int).tolist();replay_routes=[0]*len(rows)
        elif self.rule=='DER++':
            rm=self.draw(8);rc=self.draw(8)
            if len(rm):g+=np.float32(.1)*self.replay_gradient(rm,0,mse=True)
            if len(rc):g+=np.float32(.5)*self.replay_gradient(rc,0)
            accesses=rm['id'].astype(int).tolist()+rc['id'].astype(int).tolist();replay_routes=[0]*len(accesses)
        if self.rule=='PVBF-D' and self.episode>1:
            assert np.all(self.correlation>=.5) and np.all(self.correlation<=2)
            g/=self.correlation
        self.head.mask_blocks(g,active)
        norm=float(np.linalg.norm(g.astype(np.float64)));clipped=norm>10
        if clipped:g*=np.float32(10/norm)
        old=self.head.theta.copy();self.head.theta-=np.float32(self.lr)*g
        assert np.isfinite(self.head.theta).all()
        changes=self.head.block_norms(self.head.theta-old)
        assert all(changes[j]==0 for j in range(len(changes)) if j not in active)
        self.work['joint_steps']+=1
        before_last=int(self.last[context]);self.last[context]=r
        if self.history_count<50:self.history[self.history_count]=r
        else:self.history[:-1]=self.history[1:];self.history[-1]=r
        self.history_count+=1
        insertions=[]
        for x,label,image_id,logit in zip(features,y,ids,paths[served]):
            self.seen+=1
            if self.seen<=120:slot=self.seen-1
            else:
                # Counter-keyed rejection sampling implements an unbiased integer tape.
                nonce=0;limit=(2**64//self.seen)*self.seen
                while True:
                    value=int.from_bytes(hashlib.sha256(f'stage9a-reservoir-v1/{self.order}/{self.seed}/{self.seen}/{nonce}'.encode()).digest()[:8],'big')
                    if value<limit:break
                    nonce+=1
                slot=value%self.seen
            if slot<120:
                self.buffer[slot]['feature']=x;self.buffer[slot]['label']=label;self.buffer[slot]['context']=context
                self.buffer[slot]['id']=image_id;self.buffer[slot]['clock']=t;self.buffer[slot]['logits']=logit;self.buffer[slot]['route']=r
                self.size=min(120,self.size+1);insertions.append([int(image_id),int(slot)])
            self.work['reservoir_insertions']+=1
        self.step+=1
        b=self.bytes();assert b['manager']<=2097152 and b['weights']+b['manager']<=2362112
        return dict(step=t,context=context,served=served,learning=r,active=list(active),changes=changes,
                    losses=losses.tolist(),replay_ids=accesses,replay_routes=replay_routes,insertions=insertions,
                    projected=projected,projection_dot=dot,direction_norm_before_clip=norm,clipped=clipped,
                    route_switch=before_last>=0 and before_last!=r,boundary=boundary,
                    historical=self.historical.tolist(),buffer_context_counts=np.bincount(self.buffer['context'][:self.size],minlength=10).tolist())
