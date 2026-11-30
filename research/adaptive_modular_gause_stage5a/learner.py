"""Common learner: accepts current observable batches only, never evaluator objects."""
import numpy as np
from research.neural_pilot import core as n
from research.adaptive_modular_gause.core.update_rules import direction,clip
from .state import Evidence
from .environment import context,PARENTS,rng
MASK=np.zeros(16,dtype=bool)
COUNT_KEYS=('prediction_examples','score_pre_examples','current_forward_examples','current_backward_examples',
 'memory_forward_examples','memory_backward_examples','score_post_examples','discovery_examples','audit_examples',
 'evaluator_examples','unknown_examples','commits')
class Learner:
    def __init__(self,seed,rule):
        if rule not in ('sgd','agem'): raise ValueError(rule)
        self.seed=int(seed);self.rule=rule
        self.theta=np.stack([n.initialize(seed,'homogeneous',identity=i) for i in range(2)])
        self.e=Evidence();self.owner=np.array([0,1,0,1],dtype='i1');self.history=np.full(50,-1,dtype='i1')
        self.history_count=np.zeros((),dtype='<u8');self.counts=np.zeros(len(COUNT_KEYS),dtype='<u8')
    def count(self,key,value): self.counts[COUNT_KEYS.index(key)]+=value
    def server(self,s,index=None):
        t=int(self.e.g['t']) if index is None else int(index)
        return n.choose(self.e.cap[s]['ema'],np.arange(2),rng(self.seed,8400,t*5+s).random())
    def observe(self,s):
        old=int(self.e.g['previous'])
        if old!=s:
            if old>=0 and int(self.history_count):
                h=self.history[:min(50,int(self.history_count))]; ids,ct=np.unique(h,return_counts=True)
                tied=set(ids[ct==ct.max()]);recipient=next(int(i) for i in h[::-1] if i in tied)
                self.e.cap[old]['protection']=recipient
            self.history.fill(-1);self.history_count[...]=0;self.e.g['previous']=s
        self.e.g['pointers'][PARENTS[s]]=s
    def sample(self,winner,s,t):
        candidates=[k for k in range(5) if k!=s and self.e.cap[k]['protection']==winner and self.e.cap[k]['count'][0]]
        rand=rng(self.seed,8401,t);order=rand.random(5);priority=rand.random((5,7))
        candidates.sort(key=lambda k:(order[k],k));available={k:list(np.argsort(priority[k,:self.e.cap[k]['count'][0]],kind='stable')) for k in candidates}
        picked=[]
        while len(picked)<16:
            old=len(picked)
            for k in candidates:
                if available[k] and len(picked)<16: picked.append((k,available[k].pop(0)))
            if len(picked)==old: break
        if not picked: return np.empty(0,dtype=self.e.replay.dtype),np.empty(0,dtype=int)
        kk,jj=np.array(picked).T;rows=self.e.replay[kk,jj].copy()
        assert np.all(rows['id']//64<t) and s not in kk
        return rows,kk
    def step(self,z,y,qz,qy):
        t=int(self.e.g['t']);s=context(z)
        if s is None: raise ValueError('Unknown training context')
        if context(qz)!=s or len(y)!=16 or len(qy)!=16: raise ValueError('Feedback contract')
        self.observe(s);server=self.server(s)
        # Server fixed above; targets are used only from this point onward.
        pred=np.column_stack([n.forward(th,z,MASK) for th in self.theta]);self.count('prediction_examples',32)
        loss=np.mean((pred-y[:,None])**2,axis=0)
        pre=np.array([np.mean((n.forward(th,qz[:8],MASK)-qy[:8])**2) for th in self.theta]);self.count('score_pre_examples',16)
        self.e.score(s,pre,qy[:8],t)
        compat=self.e.cap['ema'][self.e.g['pointers']].T
        if t<100: winner=0
        else:
            self.owner[:],_=n.matching_assignment(compat,self.owner,np.arange(2),.1);winner=int(self.owner[PARENTS[s]])
        g=n.gradient(self.theta[winner],z,y,MASK);self.count('current_forward_examples',16);self.count('current_backward_examples',16)
        rows,kk=self.sample(winner,s,t) if self.rule=='agem' else (np.empty(0,dtype=self.e.replay.dtype),np.empty(0,dtype=int))
        m=None
        if len(rows):
            m=n.gradient(self.theta[winner],rows['z'],rows['y'],MASK)
            self.count('memory_forward_examples',len(rows));self.count('memory_backward_examples',len(rows))
        raw,info=direction(g,m,self.rule);update,norm,clipped=clip(raw,10.)
        self.theta[winner]-=.03*update;self.e.g['revisions'][winner]+=1;self.count('commits',1)
        post=float(np.mean((n.forward(self.theta[winner],qz[:8],MASK)-qy[:8])**2));self.count('score_post_examples',8)
        if int(self.history_count)<50: self.history[int(self.history_count)]=winner
        else: self.history[:-1]=self.history[1:];self.history[-1]=winner
        self.history_count[...]+=1
        self.e.insert(s,0,z,y,t);self.e.insert(s,1,qz[8:12],qy[8:12],t);self.e.insert(s,2,qz[12:],qy[12:],t)
        self.e.g['t']=t+1
        assert np.isfinite(self.theta).all() and np.bincount(self.owner,minlength=2).tolist()==[2,2]
        self.e.validate()
        return dict(t=t+1,capability=s,server=int(server),winner=winner,served_loss=float(loss[server]),
          training_losses=loss.tolist(),score_pre=pre.tolist(),score_post=post,ema=self.e.cap[s]['ema'].tolist(),
          owner=self.owner.tolist(),pointers=self.e.g['pointers'].tolist(),protection=self.e.cap['protection'].tolist(),
          sample_ids=rows['id'].tolist(),sample_capabilities=kk.tolist(),projected=bool(info['projected']),
          projection_constraint=float(info['constraint']),gradient_norm=float(np.linalg.norm(g)),direction_norm=norm,clipped=bool(clipped))
    def snapshot(self):
        return dict(theta=self.theta.copy(),evidence=self.e.raw.copy(),owner=self.owner.copy(),history=self.history.copy(),
                    history_count=self.history_count.copy(),counts=self.counts.copy())
    @classmethod
    def restore(cls,seed,rule,arrays):
        obj=cls(seed,rule);obj.e=Evidence(arrays['evidence'])
        for key in ('theta','owner','history','history_count','counts'): setattr(obj,key,arrays[key].copy())
        return obj
