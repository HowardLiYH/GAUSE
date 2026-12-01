"""Causal serving, separate feedback allocation, joint commits and historical-route replay."""
from typing import NamedTuple
import time
import numpy as np
from research.neural_pilot.core import choose
from research.adaptive_modular_gause_stage5a.environment import context,PARENTS,rng
from research.adaptive_modular_gause_stage5c.allocator import assignment,MAPS
from research.adaptive_modular_gause.core.update_rules import direction,clip
from .state import State,COUNTERS,OBS
from .model import initialize,path,all_paths,gradient,commit,WIDTHS,ROUTES,SLICES
from .common import ARCHS,RULES
from . import model as m
from . import model as model_ops

class Decision(NamedTuple):
    t:int
    capability:int
    route:int
    prediction:np.ndarray
    gate:object=None
    work:object=None

class Learner:
    __slots__=('theta','e')
    def __init__(self,seed,arch,rule):
        if arch not in ARCHS or rule not in RULES:raise ValueError((arch,rule))
        self.theta=initialize(seed,arch);self.e=State(arch,rule,seed)
    @property
    def arch(self):return ARCHS[int(self.e.g['architecture_id'])]
    @property
    def rule(self):return RULES[int(self.e.g['rule_id'])]
    @property
    def seed(self):return int(self.e.g['initialization_seed'])
    @property
    def routes(self):return ROUTES[self.arch]
    def count(self,key,n):self.e.g['work_counters'][COUNTERS.index(key)]+=n
    def forward_count(self,category,n,route=None,all_routes=False):
        modules=tuple(range(len(WIDTHS[self.arch]))) if all_routes else self.routes[route]
        self.count(category+'_forward_units',n*sum(WIDTHS[self.arch][j] for j in modules))
        if category in ('serving','scoring'):self.count(category+'_forward_calls',len(modules))
        paths=self.routes if all_routes else (self.routes[route],)
        self.count('composition_additions',n*sum(len(r)-1 for r in paths))
        if category in ('scoring','assessment','audit'):self.count(category+'_path_examples',n*len(paths))
    def backward_count(self,category,n,route,active):
        self.forward_count(category,n,route)
        overlap=[j for j in self.routes[route] if j in active]
        self.count(category+'_backward_units',n*sum(WIDTHS[self.arch][j] for j in overlap))
        self.count(category+'_backward_calls',len(overlap))
    def server(self,s,index=None):
        t=int(self.e.g['t']) if index is None else int(index)
        R=len(self.routes)
        return choose(self.e.cap[s]['ema'][:R],np.arange(R),rng(self.seed,8400,t*5+s).random())
    def observe(self,s):
        old=int(self.e.g['previous_cap']);n=int(self.e.g['history_count'])
        if self.arch=='G':
            if old!=s and old>=0:self.e.cap[old]['historical_finalized_round']=self.e.g['t']
            self.e.g['previous_cap']=s;self.e.g['pointers'][PARENTS[s]]=s
            return
        if old!=s:
            if old>=0 and n:
                hist=self.e.g['history'][:min(50,n)];ids,ct=np.unique(hist,return_counts=True)
                tied=set(ids[ct==ct.max()]);r=next(int(i) for i in hist[::-1] if i in tied)
                self.e.cap[old]['historical_route']=r
                self.e.cap[old]['dependency_mask']=self.e.g['route_masks'][r]
                self.e.cap[old]['historical_finalized_round']=self.e.g['t']
            self.e.g['history'].fill(-1);self.e.g['history_count']=0;self.e.g['previous_cap']=s
        self.e.g['pointers'][PARENTS[s]]=s
    def predict(self,z):
        s=context(z)
        if s is None:raise ValueError('Unknown training context')
        self.observe(s)
        if self.arch=='G':
            work={};gate=m.route(self.theta,z,work=work,prefix='serving_')
            pred=m.routed(self.theta,z,gate=gate,work=work,prefix='serving_')
            self.count('serving_forward_units',14*len(z));self.count('serving_forward_calls',len(np.unique(gate[1])))
            self.count('composition_additions',len(z))
            pred.flags.writeable=False
            for a in gate:a.flags.writeable=False
            return Decision(int(self.e.g['t']),s,gate[3],pred,gate,work)
        r=self.server(s);pred=path(self.theta,self.arch,z,r)
        self.forward_count('serving',len(z),r);pred.flags.writeable=False
        return Decision(int(self.e.g['t']),s,r,pred)
    def select(self,s):
        t=int(self.e.g['t'])
        if t<100:return 0
        if self.arch in ('B','E'):
            policy='balanced' if self.arch=='B' else 'nonempty'
            compat=self.e.cap['ema'][self.e.g['pointers'],:2].T
            owner,_=assignment(compat,self.e.g['ownership'],np.arange(2),.1,policy)
            self.e.g['ownership']=owner;self.count('route_objective_evaluations',len(MAPS[policy]))
            return int(owner[PARENTS[s]])
        R=len(self.routes);cost=self.e.cap[s]['ema'][:R].copy();last=int(self.e.g['last_learning_route'][s])
        if last>=0:cost+=.1*(np.arange(R)!=last)
        self.count('route_objective_evaluations',R)
        minimum=cost.min()
        return last if last>=0 and cost[last]==minimum else int(np.flatnonzero(cost==minimum)[0])
    def sample(self,route,s,t):
        if self.arch=='G':
            candidates=[k for k in range(5) if k!=s and self.e.cap[k]['historical_finalized_round'] and self.e.cap[k]['count'][0]]
        else:
            mask=int(self.e.g['route_masks'][route])
            candidates=[k for k in range(5) if k!=s and int(self.e.cap[k]['dependency_mask'])&mask and self.e.cap[k]['count'][0]]
        random=rng(self.seed,8401,t);order=random.random(5);priority=random.random((5,7))
        candidates.sort(key=lambda k:(order[k],k))
        available={k:list(np.argsort(priority[k,:self.e.cap[k]['count'][0]],kind='stable')) for k in candidates}
        picked=[]
        while len(picked)<16:
            old=len(picked)
            for k in candidates:
                if available[k] and len(picked)<16:picked.append((k,available[k].pop(0)))
            if len(picked)==old:break
        if not picked:return np.empty(0,dtype=OBS),np.empty(0,dtype=int)
        kk,jj=np.array(picked).T;rows=self.e.replay[kk,jj].copy()
        assert np.all(rows['id']//64<t) and s not in kk
        return rows,kk
    def memory_gradient(self,rows,kk,active,count=True,work=None):
        if not len(rows):return None
        if self.arch=='G':
            local={} if work is None else work
            before_forward=local.get('history_expert_forward_unit_examples',0);before_backward=local.get('history_expert_backward_unit_examples',0);before_calls=local.get('history_expert_backward_calls',0)
            value=m.routed_gradient(self.theta,rows['z'],rows['y'],active=active,work=local,prefix='history_')
            if count:
                self.count('history_examples',len(rows));self.count('history_forward_units',local['history_expert_forward_unit_examples']-before_forward)
                self.count('history_backward_units',local.get('history_expert_backward_unit_examples',0)-before_backward)
                self.count('history_backward_calls',local.get('history_expert_backward_calls',0)-before_calls)
                self.count('composition_additions',len(rows))
            return value
        routes=self.e.cap['historical_route'][kk];distinct=np.unique(routes)
        if count:self.count('history_examples',len(rows))
        if len(distinct)==1:
            r=int(distinct[0])
            if count:self.backward_count('history',len(rows),r,active)
            return gradient(self.theta,self.arch,rows['z'],rows['y'],r,active)
        out=np.zeros(sum(14*WIDTHS[self.arch][j] for j in active))
        for r in distinct:
            r=int(r);subset=rows[routes==r]
            if count:self.backward_count('history',len(subset),r,active)
            out+=len(subset)/len(rows)*gradient(self.theta,self.arch,subset['z'],subset['y'],r,active)
        return out
    def learn(self,z,y,qz,qy,decision):
        if self.arch=='G':return self.learn_routed(z,y,qz,qy,decision)
        timing_start=time.process_time()
        t=int(self.e.g['t']);s=context(z)
        if (decision.t,decision.capability)!=(t,s):raise ValueError('Stale/wrong pre-feedback decision')
        if context(qz)!=s or len(y)!=16 or len(qy)!=16:raise ValueError('Feedback contract')
        if not all(np.isfinite(a).all() for a in (z,y,qz,qy)):raise ValueError('Nonfinite observation')
        # Whole-path losses are trace-only; allocation only reads quality-feedback EMA.
        predictions=all_paths(self.theta,self.arch,z);self.forward_count('current',len(y),all_routes=True)
        assert np.array_equal(predictions[:,decision.route],decision.prediction)
        loss=np.mean((predictions-y[:,None])**2,axis=0)
        scoring_start=time.process_time()
        scored=all_paths(self.theta,self.arch,qz[:8]);self.forward_count('scoring',8,all_routes=True)
        pre=np.array([np.mean((scored[:,r]-qy[:8])**2) for r in range(len(self.routes))])
        self.e.score(s,pre,qy[:8],t);self.count('ema_entries_updated',len(self.routes))
        scoring_cpu=time.process_time()-scoring_start
        r=self.select(s);active=self.routes[r];self.e.g['last_learning_route'][s]=r
        before=self.theta.copy() if (t+1)%10==0 else None
        g=gradient(self.theta,self.arch,z,y,r);self.backward_count('current',len(y),r,active)
        rows,kk=self.sample(r,s,t) if self.rule=='agem' else (np.empty(0,dtype=OBS),np.empty(0,dtype=int))
        m=self.memory_gradient(rows,kk,active)
        raw,info=direction(g,m,self.rule);update,norm,clipped=clip(raw,10.)
        if m is not None:self.count('projection_calls',1)
        self.count('projection_conflicts',int(info['projected']));self.count('clipped_commits',int(clipped))
        changed_blocks=commit(self.theta,self.arch,active,update)
        for j in active:self.e.g['module_commits'][j]+=1
        self.count('joint_commits',1)
        post=float(np.mean((path(self.theta,self.arch,qz[:8],r)-qy[:8])**2));self.forward_count('postscore',8,r)
        n=int(self.e.g['history_count'])
        if n<50:self.e.g['history'][n]=r
        else:self.e.g['history'][:-1]=self.e.g['history'][1:];self.e.g['history'][-1]=r
        self.e.g['history_count']+=1
        self.e.insert(s,0,z,y,t);self.e.insert(s,1,qz[8:12],qy[8:12],t);self.e.insert(s,2,qz[12:],qy[12:],t)
        rounding=self.e.record_predictions(s,np.full(len(y),decision.route),np.full(len(y),.5 if self.arch in ('C','D','H') else 1.),t)
        self.e.g['t']=t+1
        assert np.isfinite(self.theta).all()
        self.e.validate()
        record=dict(t=t+1,capability=s,server=decision.route,winner=r,served_loss=float(loss[decision.route]),
            training_losses=loss.tolist(),score_pre=pre.tolist(),score_post=post,ema=self.e.cap[s]['ema'][:len(self.routes)].tolist(),
            owner=self.e.g['ownership'].tolist(),pointers=self.e.g['pointers'].tolist(),protection=self.e.cap['historical_route'].tolist(),
            dependency_masks=self.e.cap['dependency_mask'].tolist(),active_modules=list(active),sample_ids=rows['id'].tolist(),sample_capabilities=kk.tolist(),
            projected=bool(info['projected']),projection_constraint=float(info['constraint']),gradient_norm=float(np.linalg.norm(g)),direction_norm=norm,clipped=bool(clipped),
            nonzero_blocks=changed_blocks)
        record['metadata_rounding_error']=rounding
        record['learning_cpu_seconds']=time.process_time()-timing_start;record['quality_scoring_cpu_seconds']=scoring_cpu
        if before is not None:record['_geometry']=(before,g,raw,update,m)
        return record
    def learn_routed(self,z,y,qz,qy,decision):
        timing_start=time.process_time();t=int(self.e.g['t']);s=context(z)
        if (decision.t,decision.capability)!=(t,s) or decision.gate is None:raise ValueError('Stale/missing causal route')
        if context(qz)!=s or len(y)!=16 or len(qy)!=16:raise ValueError('Feedback contract')
        if not all(np.isfinite(a).all() for a in (z,y,qz,qy)):raise ValueError('Nonfinite observation')
        work=dict(decision.work);gate=decision.gate;active=tuple(int(x) for x in np.unique(gate[1]))
        # Trace-only clamped paths do not determine training decisions.
        predictions=m.clamped_paths(self.theta,z,work=work,prefix='trace_');self.forward_count('current',len(y),all_routes=True)
        losses=np.mean((predictions-y[:,None])**2,axis=0)
        score_start=time.process_time();scored=m.clamped_paths(self.theta,qz[:8],work=work,prefix='scoring_')
        self.forward_count('scoring',8,all_routes=True);pre=np.array([np.mean((scored[:,r]-qy[:8])**2) for r in range(6)])
        self.e.score(s,pre,qy[:8],t);self.count('ema_entries_updated',6);score_cpu=time.process_time()-score_start
        before=self.theta.copy() if (t+1)%10==0 else None;gate_before=self.theta[392:].copy()
        g=m.routed_gradient(self.theta,z,y,active=active,gate=gate,work=work,prefix='current_')
        self.count('current_forward_units',work['current_expert_forward_unit_examples']);self.count('current_backward_units',work['current_expert_backward_unit_examples'])
        self.count('current_backward_calls',work['current_expert_backward_calls']);self.count('composition_additions',len(y))
        rows,kk=self.sample(None,s,t) if self.rule=='agem' else (np.empty(0,dtype=OBS),np.empty(0,dtype=int))
        memory=self.memory_gradient(rows,kk,active,work=work)
        raw,info=direction(g,memory,self.rule);update,norm,clipped=clip(raw,10.)
        if memory is not None:self.count('projection_calls',1)
        self.count('projection_conflicts',int(info['projected']));self.count('clipped_commits',int(clipped))
        changed=m.commit(self.theta,'G',active,update)
        for j in active:self.e.g['module_commits'][j]+=1
        self.count('joint_commits',1)
        postpred=m.routed(self.theta,qz[:8],work=work,prefix='postscore_')
        self.count('postscore_forward_units',work['postscore_expert_forward_unit_examples']);self.count('composition_additions',8)
        post=float(np.mean((postpred-qy[:8])**2))
        self.e.insert(s,0,z,y,t);rounding=self.e.record_predictions(s,gate[3],gate[2][:,0],t)
        self.e.insert(s,1,qz[8:12],qy[8:12],t);self.e.insert(s,2,qz[12:],qy[12:],t)
        self.e.g['t']=t+1;assert np.isfinite(self.theta).all();self.e.validate()
        record=dict(t=t+1,capability=s,server=gate[3].tolist(),winner=gate[3].tolist(),served_loss=float(np.mean((decision.prediction-y)**2)),
          prediction_routes=gate[3].tolist(),prediction_probabilities=gate[2].tolist(),prediction_logits=gate[0].tolist(),
          training_losses=losses.tolist(),score_pre=pre.tolist(),score_post=post,ema=self.e.cap[s]['ema'].tolist(),
          owner=self.e.g['ownership'].tolist(),pointers=self.e.g['pointers'].tolist(),protection=self.e.cap['historical_route'].tolist(),
          dependency_masks=self.e.cap['dependency_mask'].tolist(),active_modules=list(active),sample_ids=rows['id'].tolist(),sample_capabilities=kk.tolist(),
          projected=bool(info['projected']),projection_constraint=float(info['constraint']),gradient_norm=float(np.linalg.norm(g)),direction_norm=norm,
          clipped=bool(clipped),nonzero_blocks=changed,router_changed=not np.array_equal(gate_before,self.theta[392:]),
          metadata_rounding_error=rounding,routing_work=work,quality_scoring_cpu_seconds=score_cpu,learning_cpu_seconds=time.process_time()-timing_start)
        if before is not None:record['_geometry']=(before,g,raw,update,memory)
        return record

    def step(self,z,y,qz,qy):return self.learn(z,y,qz,qy,self.predict(z))
    def snapshot(self):return dict(theta=self.theta.copy(),evidence=self.e.raw.copy())
    @classmethod
    def restore(cls,arrays):
        obj=cls.__new__(cls);obj.theta=arrays['theta'].copy();obj.e=State('A','sgd',0,arrays['evidence'])
        obj.e.validate();return obj

def assess(learner):
    """Same online audit-consumption contract, no persistent estimator caches."""
    e=learner.e;out=[]
    for s in range(5):
        m=e.cap[s];n=int(m['count'][1]);zero=float(m['zero_sum']/64) if m['zero_count']==64 else None
        means=variances=ses=None;router_work={}
        if n:
            rows=e.discovery[s,:n];pred=model_ops.clamped_paths(learner.theta,rows['z'],work=router_work,prefix='assessment_') if learner.arch=='G' else all_paths(learner.theta,learner.arch,rows['z'])
            learner.forward_count('assessment',n,all_routes=True)
            values=[(pred[:,r]-rows['y'])**2 for r in range(len(learner.routes))]
            means=np.array([v.mean() for v in values]);variances=np.array([v.var(ddof=1) for v in values]);ses=np.sqrt(variances/n)
            m['discovery_queries']+=1
        candidate=bool(e.eligible(s) and e.ages(s)[0]<=300 and np.any((means+2*ses<=.5*zero)|(means-2*ses>.5*zero)))
        ready=e.audit_ready(s);query=bool(candidate and ready and e.ages(s,2)[0]<=300)
        audit=None
        if query:
            rows=e.audit[s];pred=model_ops.clamped_paths(learner.theta,rows['z'],work=router_work,prefix='audit_') if learner.arch=='G' else all_paths(learner.theta,learner.arch,rows['z']);learner.forward_count('audit',8,all_routes=True)
            audit=[float(np.mean((pred[:,r]-rows['y'])**2)) for r in range(len(learner.routes))];e.consume(s)
        out.append(dict(t=int(e.g['t']),capability=s,candidate=candidate,queried=query,audit_block=int(m['audit_block']),
            count=m['count'].tolist(),pos=m['pos'].tolist(),consumed=int(m['consumed']),audit_mean=audit,
            discovery_mean=None if means is None else means.tolist(),discovery_se=None if ses is None else ses.tolist(),routing_work=router_work))
    return out
