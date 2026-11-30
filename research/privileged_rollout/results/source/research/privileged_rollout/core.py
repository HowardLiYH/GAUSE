"""Only intervention: fresh privileged assessment data for unchanged one-step U."""
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from research.interference_allocation import core as c
n=c.n;CFG=c.CFG;BATCH=256;VERSION='privileged_fresh_utility_v1';ARM='privileged'

class FreshAssessments:
    def __init__(self,stream,size=BATCH):
        self.stream=stream;self.size=size
    def at(self,t,r,seen):
        available=np.asarray(seen,dtype=bool).copy();available[r]=True;data={}
        for s in np.flatnonzero(available):
            s=int(s)
            # In this generator the sole change is first encountered on active A at 4*block.
            target=4 if s==0 and self.stream.changed and t>=4*self.stream.cfg.block else s
            x=n.rng(self.stream.seed,760000+8*t+2*s).normal(size=(self.size,8))
            noise=self.stream.cfg.noise*n.rng(self.stream.seed,760001+8*t+2*s).normal(size=self.size)
            z=n.with_label(x,s);y=n.normalized_target(x,self.stream.directions[target],self.stream.target_family[target])+noise
            z.flags.writeable=False;y.flags.writeable=False;data[s]=(z,y)
        return data

def data_digest(data):
    h=hashlib.sha256()
    for s,(z,y) in sorted(data.items()):h.update(str(s).encode());h.update(z.tobytes());h.update(y.tobytes())
    return np.frombuffer(h.digest(),dtype=np.uint8).copy()

def preview(theta,ids,data,z,y,caches,cfg,costs,seen,r):
    before=c.assessment(dict(theta=theta,ids=ids),data,costs);after=np.stack([before.copy(),before.copy()]);candidates=[];norms=[];clips=[]
    for j in range(2):
        mask=n.activation_mask('homogeneous',False,int(ids[j]));candidate,norm,clip=c.candidate(theta[j],z,y,mask,cfg,caches[j]);candidates.append(candidate);norms.append(norm);clips.append(clip)
        costs[2]+=1;costs[3]+=len(y);costs[4]+=1;costs[5]+=candidate.nbytes
        for s,(zz,yy) in data.items():
            pred=n.forward(candidate,zz,mask);after[j,j,s]=np.mean((pred-yy)**2);costs[0]+=1;costs[1]+=len(yy);costs[6]+=len(yy)
    return before,after,candidates,norms,clips,c.objective(before,after,r,seen)

def step(state,r,z,y,qz,qy,data,cfg,us,ua):
    ids=state['ids'];seen=state['seen']>0;expected=set(np.flatnonzero(seen))|{r};assert set(data)==expected
    costs=np.zeros(len(c.COSTS),dtype=int);server=n.choose_server(state,r,us);ties=state['ema'][:,r]==state['ema'][:,r].min()
    pred,caches=n.predictions(state,z,n.masks(state,'homogeneous','v4_derived'));losses=np.mean((pred-y[:,None])**2,axis=0);costs[0]+=2;costs[1]+=2*len(y)
    ema=state['ema'].copy();ema[:,r]=(1-cfg.ema_rate)*ema[:,r]+cfg.ema_rate*losses
    before,after,candidates,norms,clips,(g,d,u,delta,transfer)=preview(state['theta'],ids,data,z,y,caches,cfg,costs,seen,r)
    gi=n.choose(g,ids,ua,True);winner=n.choose(u,ids,ua,True);identity=int(ids[winner]);state['theta'][winner]=candidates[winner]
    qloss=float(np.mean((n.forward(state['theta'][winner],qz,n.activation_mask('homogeneous',False,identity))-qy)**2));costs[0]+=1;costs[1]+=len(qy);costs[6]+=len(qy)
    t=state['t'];previous=int(state['last'][r]);state['last'][r]=identity;state['counts'][winner,r]+=1;state['seen'][r]+=1;state['ema']=ema;state['t']+=1
    c.append_memory(state,r,qz,qy,t)
    result=dict(loss=float(losses[server]),all_loss=losses,winner_id=identity,server_id=int(ids[server]),q_post=1/(1+qloss/cfg.loss_scale),grad_norm=float(norms[winner]),clipped=int(clips[winner]),tie_count=int(ties.sum()),tie_expected_loss=float(losses[ties].mean()),map_switches=0,recipient_switch=int(previous>=0 and previous!=identity),preview_valid=1,estimated_gain=g,estimated_damage=d,estimated_utility=u,estimated_delta=delta,estimated_transfer=transfer,assessment_before=before,assessment_after=after,gain_id=int(ids[gi]),utility_id=identity,all_negative=int(u.max()<0),exact_utility_tie=int(u[0]==u[1]),near_utility_tie=int(abs(u[0]-u[1])<=1e-8),native_costs=costs,individual_gain=np.array([before[j,r]-after[j,j,r] for j in range(2)]))
    return result,dict(candidates=candidates,caches=caches,seen=seen)

def simulate(stream,seed,start,cfg=CFG,*,size=BATCH,checkpoint=None,identity=None,stop_at=None,diagnostics=True,assessments=None):
    identity=json.loads(json.dumps(identity or dict(version=VERSION,seed=seed,stream=stream.hash,size=size,diagnostics=diagnostics),sort_keys=True))
    if checkpoint and Path(checkpoint).exists():
        state,tr,events,meta=c.load_checkpoint(checkpoint)
        if meta!=identity:raise ValueError('checkpoint identity mismatch')
    else:
        state,tr,events=copy.deepcopy(start)
        assert state['t']==cfg.block,'Load the unchanged shared A prefix'
        for k in ('practical_gain','practical_damage','practical_utility','practical_transfer'):tr[k]=np.zeros((stream.T,2))
        tr.update(practical_delta=np.zeros((stream.T,2,4)),practical_gain_id=np.full(stream.T,-1,dtype=int),practical_utility_id=np.full(stream.T,-1,dtype=int),assessment_sizes=np.zeros((stream.T,4),dtype=int),assessment_digest=np.zeros((stream.T,32),dtype=np.uint8),privileged_examples=np.zeros(stream.T,dtype=int),sampler_cpu=np.zeros(stream.T))
    sampler=assessments or FreshAssessments(stream,size);tape=c.tapes(seed,stream.T);recorded={(e['block'],e['updates']) for e in events};end=stream.T if stop_at is None else min(stop_at,stream.T)
    while state['t']<end:
        t=state['t'];block,k=divmod(t,cfg.block);r=int(stream.regimes[t]);us=tape['serving'][t];ua=tape['allocation'][t]
        if diagnostics and k==0 and (block,0) not in recorded:events.append(n.evaluate(state,stream,seed,'homogeneous','v4_derived',block,0));recorded.add((block,0))
        if diagnostics:
            begin=time.process_time();theta_before=state['theta'].copy();before=n.competence_matrix(state,stream.dz,stream.dy,'homogeneous','v4_derived');servers=[n.choose_server(state,s,us) for s in range(4)];memory_before=c.datasets(state,r,stream.qz[t],stream.qy[t]);owner=state['owner'].copy()
            tr['observer_costs'][t,0]+=10;tr['observer_costs'][t,1]+=10*cfg.diag_size;tr['observer_costs'][t,4]+=2;tr['observer_costs'][t,5]+=theta_before.nbytes;tr['observer_cpu'][t]+=time.process_time()-begin
        begin=time.process_time();data=sampler.at(t,r,state['seen']>0);tr['sampler_cpu'][t]=time.process_time()-begin;tr['assessment_digest'][t]=data_digest(data)
        for s,(_,yy) in data.items():tr['assessment_sizes'][t,s]=len(yy)
        tr['privileged_examples'][t]=sum(len(yy) for _,yy in data.values())
        begin=time.process_time();v,context=step(state,r,stream.z[t],stream.y[t],stream.qz[t],stream.qy[t],data,cfg,us,ua);tr['native_cpu'][t]=time.process_time()-begin
        for key,value in v.items():tr[key][t]=value
        tr['phase'][t]=c.phase(block,stream.changed);tr['memory_counts'][t]=state['mem_n'];tr['ema'][t]=state['ema'];tr['loga'][t]=state['loga'];tr['assignment'][t]=state['last'];tr['declared_map'][t]=state['owner']
        if diagnostics:
            begin=time.process_time();after=np.stack([before.copy(),before.copy()]);targets=n.current_targets(block,stream.changed)
            for j,candidate in enumerate(context['candidates']):
                for s in range(5):
                    pred=n.forward(candidate,stream.dz[s],n.activation_mask('homogeneous',False,int(state['ids'][j])));after[j,j,s]=np.mean((pred-stream.dy[s])**2);tr['observer_costs'][t,0]+=1;tr['observer_costs'][t,1]+=cfg.diag_size
            winner=int(np.flatnonzero(state['ids']==v['winner_id'])[0]);tr['candidate_commit_error'][t]=np.max(np.abs(state['theta'][winner]-context['candidates'][winner]))
            g,d,u,delta,transfer=c.objective(before[:,targets],after[:,:,targets],r,context['seen'])
            for key,value in [('gain',g),('damage',d),('utility',u),('delta',delta),('transfer',transfer)]:tr['reference_'+key][t]=value
            tr['reference_after'][t]=after;tr['diagnostic_before'][t]=before;tr['diagnostic_after'][t]=after[winner]
            tr['dormant_delta'][t]=[after[winner,servers[s],targets[s]]-before[servers[s],targets[s]] for s in range(4)]
            tr['reference_utility_id'][t]=state['ids'][n.choose(u,state['ids'],ua,True)];tr['reference_gain_id'][t]=state['ids'][n.choose(g,state['ids'],ua,True)]
            cost=np.zeros(len(c.COSTS),dtype=int);pb=c.assessment(dict(theta=theta_before,ids=state['ids']),memory_before,cost);pa=np.stack([pb.copy(),pb.copy()]);memory=sum(len(y) for s,(_,y) in memory_before.items() if s!=r);cost[8]+=memory;cost[7]+=2*memory
            for j,candidate in enumerate(context['candidates']):
                for s,(zz,yy) in memory_before.items():
                    pred=n.forward(candidate,zz,n.activation_mask('homogeneous',False,int(state['ids'][j])));pa[j,j,s]=np.mean((pred-yy)**2);cost[0]+=1;cost[1]+=len(yy);cost[6]+=len(yy)
                    if s!=r:cost[7]+=len(yy)
            pg,pd,pu,pdelta,pt=c.objective(pb,pa,r,context['seen'])
            for key,value in [('gain',pg),('damage',pd),('utility',pu),('delta',pdelta),('transfer',pt)]:tr['practical_'+key][t]=value
            tr['practical_gain_id'][t]=state['ids'][n.choose(pg,state['ids'],ua,True)];tr['practical_utility_id'][t]=state['ids'][n.choose(pu,state['ids'],ua,True)];tr['observer_costs'][t]+=cost
            match,_=n.matching_assignment(state['ema'],owner,state['ids'],cfg.switch_cost);mm,_=n.matching_assignment(pb,owner,state['ids'],cfg.switch_cost);tr['counterfactual_matching_id'][t]=match[r];tr['counterfactual_memory_matching_id'][t]=mm[r]
            tr['observer_cpu'][t]+=time.process_time()-begin
            if k+1 in n.CHECKPOINTS or k+1==cfg.block:events.append(n.evaluate(state,stream,seed,'homogeneous','v4_derived',block,k+1))
        if checkpoint and (k+1==cfg.block or state['t']==end):n.checkpoint_save(checkpoint,state,tr,events,identity)
    return state,tr,events
