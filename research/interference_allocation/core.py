"""Causal population update allocation with assessment-only FIFO memory."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np
from research.neural_pilot import core as n
from research.assignment_followup.core import save,sha,load_checkpoint,family_metadata,tapes,metrics as old_metrics

CFG=replace(n.Config(),lr=.1,lam=1.5,switch_cost=.03,fixed_map=n.FIRST_FIT)
ARMS=('matching','memory_matching','gain','utility')
VERSION='interference_allocation_v1';CAPACITY=32
PHASES={0:'shared_A',1:'new_task',2:'unchanged_return',3:'changed_return'}
COSTS=('forward_calls','forward_examples','gradients','gradient_examples','candidate_vectors','candidate_bytes',
       'assessment_forward_examples','memory_forward_examples','memory_examples_read')


def select_environments():
    groups={g:[] for g in ('0011','0101','0110')};inspected=[]
    for seed in range(16001,16101):
        family,group=family_metadata(seed);chosen=len(groups[group])<2
        row=dict(seed=seed,family=family,group=group,selected=chosen);inspected.append(row)
        if chosen:groups[group].append(row)
        if all(len(v)==2 for v in groups.values()):break
    assert all(len(v)==2 for v in groups.values())
    return dict(procedure='ascending 16001..16100; first two per grouping; metadata only',inspected=inspected,
                environments=sorted(sum(groups.values(),[]),key=lambda x:x['seed']))


def new_state(seed,cfg=CFG,permute=False):
    state=n.new_state(seed,'homogeneous','v4_derived',cfg,permute)
    state.update(mem_z=np.zeros((4,CAPACITY,12)),mem_y=np.zeros((4,CAPACITY)),mem_t=np.full((4,CAPACITY),-1,dtype=int),
                 mem_n=np.zeros(4,dtype=int),compat=np.full((2,4),cfg.loss_scale))
    return state


def append_memory(state,r,z,y,t):
    count=int(state['mem_n'][r]);keep=min(CAPACITY,count+len(y))
    zz=np.concatenate((state['mem_z'][r,:count],z),axis=0)[-CAPACITY:]
    yy=np.concatenate((state['mem_y'][r,:count],y))[-CAPACITY:]
    tt=np.r_[state['mem_t'][r,:count],np.full(len(y),t,dtype=int)][-CAPACITY:]
    state['mem_z'][r]=0;state['mem_y'][r]=0;state['mem_t'][r]=-1
    state['mem_z'][r,:keep]=zz;state['mem_y'][r,:keep]=yy;state['mem_t'][r,:keep]=tt;state['mem_n'][r]=keep


def datasets(state,r,qz,qy):
    result={int(s):(state['mem_z'][s,:k],state['mem_y'][s,:k]) for s,k in enumerate(state['mem_n']) if k>0 and s!=r}
    result[r]=(qz,qy)
    return result


def objective(before,after,r,seen):
    """before: learner×task; after: candidate×learner×task. Min AFTER task averages."""
    delta=after.min(axis=1)-before.min(axis=0)[None,:]
    inactive=np.asarray(seen,dtype=bool).copy();inactive[r]=False
    gain=-delta[:,r];damage=np.maximum(delta[:,inactive],0).sum(axis=1)
    transfer=np.maximum(-delta[:,inactive],0).sum(axis=1)
    return gain,damage,gain-damage,delta,transfer


def candidate(theta,z,y,mask,cfg,saved=None):
    gradient=n.gradient(theta,z,y,mask,saved);norm=float(np.linalg.norm(gradient));clipped=norm>cfg.clip_norm
    if clipped:gradient*=cfg.clip_norm/norm
    return theta-cfg.lr*gradient,norm,int(clipped)


def assessment(state,data,cost):
    result=np.full((2,4),CFG.loss_scale)
    for s,(z,y) in data.items():
        for j,identity in enumerate(state['ids']):
            pred=n.forward(state['theta'][j],z,n.activation_mask('homogeneous',False,int(identity)))
            result[j,s]=np.mean((pred-y)**2);cost[0]+=1;cost[1]+=len(y);cost[6]+=len(y)
    return result


def step(state,r,z,y,qz,qy,arm,cfg,us,ua,force_id=None):
    """Only practical data/state enter this function; no stream or evaluator object."""
    if arm not in ARMS:raise ValueError('Unknown arm')
    costs=np.zeros(len(COSTS),dtype=int);ids=state['ids'];mask_list=n.masks(state,'homogeneous','v4_derived')
    server=n.choose_server(state,r,us);tie=state['ema'][:,r]==state['ema'][:,r].min()
    pred,caches=n.predictions(state,z,mask_list);losses=np.mean((pred-y[:,None])**2,axis=0)
    costs[0]+=2;costs[1]+=2*len(y)
    ema=state['ema'].copy();ema[:,r]=(1-cfg.ema_rate)*ema[:,r]+cfg.ema_rate*losses
    seen=state['seen']>0;before=np.zeros((2,4));after=np.zeros((2,2,4));g=d=u=np.zeros(2);delta=np.zeros((2,4));transfer=np.zeros(2)
    proposed=[None,None];norms=np.zeros(2);clips=np.zeros(2,dtype=int);map_switches=0;gain_id=utility_id=-1
    preview=force_id is None and arm in ('gain','utility')
    data=datasets(state,r,qz,qy) if force_id is None and arm!='matching' else {}
    memory_examples=sum(len(yy) for s,(_,yy) in data.items() if s!=r)
    if data:
        costs[8]+=memory_examples;before=assessment(state,data,costs);costs[7]+=2*memory_examples
    if force_id is not None:winner=int(np.flatnonzero(ids==force_id)[0])
    elif arm in ('matching','memory_matching'):
        compatibility=ema if arm=='matching' else before
        owner,_=n.matching_assignment(compatibility,state['owner'],ids,cfg.switch_cost)
        map_switches=int(np.sum(owner!=state['owner']));state['owner']=owner
        if arm=='memory_matching':state['compat']=before.copy()
        winner=int(np.flatnonzero(ids==owner[r])[0])
    else:
        for j in range(2):
            proposed[j],norms[j],clips[j]=candidate(state['theta'][j],z,y,mask_list[j],cfg,caches[j])
            costs[2]+=1;costs[3]+=len(y);costs[4]+=1;costs[5]+=proposed[j].nbytes
            after[j]=before.copy()
            for s,(zz,yy) in data.items():
                prediction=n.forward(proposed[j],zz,mask_list[j]);after[j,j,s]=np.mean((prediction-yy)**2)
                costs[0]+=1;costs[1]+=len(yy);costs[6]+=len(yy)
                if s!=r:costs[7]+=len(yy)
        g,d,u,delta,transfer=objective(before,after,r,seen)
        gain=n.choose(g,ids,ua,True);utility=n.choose(u,ids,ua,True)
        gain_id=int(ids[gain]);utility_id=int(ids[utility]);winner=gain if arm=='gain' else utility
    if proposed[winner] is None:
        proposed[winner],norms[winner],clips[winner]=candidate(state['theta'][winner],z,y,mask_list[winner],cfg,caches[winner])
        costs[2]+=1;costs[3]+=len(y);costs[4]+=1;costs[5]+=proposed[winner].nbytes
    # Exact selected candidate is committed once, without another gradient/update.
    state['theta'][winner]=proposed[winner]
    if preview:qloss=float(after[winner,winner,r])
    else:
        qloss=float(np.mean((n.forward(state['theta'][winner],qz,mask_list[winner])-qy)**2))
        costs[0]+=1;costs[1]+=len(qy);costs[6]+=len(qy)
    qpost=1/(1+qloss/cfg.loss_scale)
    if force_id is not None:
        state['loga'][winner,r]+=cfg.eta*qpost;state['loga'][winner]-=n._logsumexp(state['loga'][winner])
    identity=int(ids[winner]);previous=int(state['last'][r]);t=state['t']
    state['last'][r]=identity;state['counts'][winner,r]+=1;state['seen'][r]+=1;state['ema']=ema;state['t']+=1
    append_memory(state,r,qz,qy,t)
    result=dict(loss=float(losses[server]),all_loss=losses,winner_id=identity,server_id=int(ids[server]),
                q_post=qpost,grad_norm=float(norms[winner]),clipped=int(clips[winner]),tie_count=int(tie.sum()),
                tie_expected_loss=float(losses[tie].mean()),map_switches=map_switches,recipient_switch=int(previous>=0 and identity!=previous),
                preview_valid=int(preview),estimated_gain=g,estimated_damage=d,estimated_utility=u,estimated_delta=delta,
                estimated_transfer=transfer,assessment_before=before,assessment_after=after,gain_id=gain_id,utility_id=utility_id,
                all_negative=int(preview and u.max()<0),exact_utility_tie=int(preview and u[0]==u[1]),
                near_utility_tie=int(preview and abs(u[0]-u[1])<=1e-8),native_costs=costs)
    if preview:
        result['individual_gain']=np.array([before[j,r]-after[j,j,r] for j in range(2)])
    else:result['individual_gain']=np.zeros(2)
    return result,dict(candidates=proposed,caches=caches,gradient_norms=norms,clipped=clips,seen=seen)


def phase(block,changed):return 0 if block==0 else 1 if block<4 else 3 if changed and n.SCHEDULE[block]==0 else 2


def new_trace(stream):
    tr=n.new_trace(stream);tr.pop('scores');T=stream.T
    for key in ('phase','preview_valid','gain_id','utility_id','all_negative','exact_utility_tie','near_utility_tie',
                'reference_utility_id','reference_gain_id','counterfactual_matching_id','counterfactual_memory_matching_id'):
        tr[key]=np.zeros(T,dtype=int)
    for key in ('estimated_gain','estimated_damage','estimated_utility','estimated_transfer','individual_gain',
                'reference_gain','reference_damage','reference_utility','reference_transfer'):
        tr[key]=np.zeros((T,2))
    tr.update(estimated_delta=np.zeros((T,2,4)),reference_delta=np.zeros((T,2,4)),
              assessment_before=np.zeros((T,2,4)),assessment_after=np.zeros((T,2,2,4)),
              reference_after=np.zeros((T,2,2,5)),native_costs=np.zeros((T,len(COSTS)),dtype=int),
              observer_costs=np.zeros((T,len(COSTS)),dtype=int),memory_counts=np.zeros((T,4),dtype=int),
              native_cpu=np.zeros(T),observer_cpu=np.zeros(T),candidate_commit_error=np.zeros(T))
    return tr


def simulate(stream,arm,seed,cfg=CFG,*,start=None,checkpoint=None,identity=None,stop_at=None,diagnostics=True,permute=False):
    identity=json.loads(json.dumps(identity or dict(version=VERSION,stream=stream.hash,arm=arm,seed=seed,diagnostics=diagnostics,permute=permute),sort_keys=True))
    if checkpoint and Path(checkpoint).exists():
        state,tr,events,meta=load_checkpoint(checkpoint)
        if meta!=identity:raise ValueError('checkpoint identity mismatch')
    elif start is not None:state,tr,events=copy.deepcopy(start)
    else:state=new_state(seed,cfg,permute);tr=new_trace(stream);events=[]
    tape=tapes(seed,stream.T);recorded={(e['block'],e['updates']) for e in events};end=stream.T if stop_at is None else min(stop_at,stream.T)
    while state['t']<end:
        t=state['t'];block,k=divmod(t,cfg.block);r=int(stream.regimes[t]);us=tape['serving'][t];ua=tape['allocation'][t]
        if diagnostics and k==0 and (block,0) not in recorded:
            events.append(n.evaluate(state,stream,seed,'homogeneous','v4_derived',block,0));recorded.add((block,0))
        if diagnostics:
            begin=time.process_time();theta_before=state['theta'].copy();before=n.competence_matrix(state,stream.dz,stream.dy,'homogeneous','v4_derived')
            servers=[n.choose_server(state,s,us) for s in range(4)];owner_before=state['owner'].copy();memory_before=datasets(state,r,stream.qz[t],stream.qy[t])
            old_ema=state['ema'].copy();tr['observer_cpu'][t]+=time.process_time()-begin
            tr['observer_costs'][t,0]+=10;tr['observer_costs'][t,1]+=10*cfg.diag_size
            tr['observer_costs'][t,4]+=2;tr['observer_costs'][t,5]+=theta_before.nbytes
        begin=time.process_time()
        v,context=step(state,r,stream.z[t],stream.y[t],stream.qz[t],stream.qy[t],arm,cfg,us,ua,force_id=0 if block==0 else None)
        tr['native_cpu'][t]=time.process_time()-begin
        for key,value in v.items():tr[key][t]=value
        tr['phase'][t]=phase(block,stream.changed);tr['memory_counts'][t]=state['mem_n'];tr['ema'][t]=state['ema'];tr['loga'][t]=state['loga']
        tr['assignment'][t]=state['last'];tr['declared_map'][t]=state['owner']
        if diagnostics:
            begin=time.process_time();after=np.empty((2,2,5));targets=n.current_targets(block,stream.changed)
            for j in range(2):
                cand=context['candidates'][j]
                if cand is None:
                    cand,_,_=candidate(theta_before[j],stream.z[t],stream.y[t],n.activation_mask('homogeneous',False,int(state['ids'][j])),cfg,context['caches'][j])
                    tr['observer_costs'][t,2]+=1;tr['observer_costs'][t,3]+=cfg.batch;tr['observer_costs'][t,4]+=1;tr['observer_costs'][t,5]+=cand.nbytes
                after[j]=before.copy()
                for target in range(5):
                    pred=n.forward(cand,stream.dz[target],n.activation_mask('homogeneous',False,int(state['ids'][j])))
                    after[j,j,target]=np.mean((pred-stream.dy[target])**2)
                    tr['observer_costs'][t,0]+=1;tr['observer_costs'][t,1]+=cfg.diag_size
            winner=int(np.flatnonzero(state['ids']==v['winner_id'])[0]);committed=context['candidates'][winner]
            tr['candidate_commit_error'][t]=np.max(np.abs(state['theta'][winner]-committed))
            g,d,u,delta,transfer=objective(before[:,targets],after[:,:,targets],r,context['seen'])
            tr['reference_gain'][t]=g;tr['reference_damage'][t]=d;tr['reference_utility'][t]=u;tr['reference_delta'][t]=delta;tr['reference_transfer'][t]=transfer
            tr['reference_after'][t]=after;tr['diagnostic_before'][t]=before;tr['diagnostic_after'][t]=after[winner]
            tr['dormant_delta'][t]=[after[winner,servers[s],targets[s]]-before[servers[s],targets[s]] for s in range(4)]
            tr['reference_utility_id'][t]=state['ids'][n.choose(u,state['ids'],ua,True)];tr['reference_gain_id'][t]=state['ids'][n.choose(g,state['ids'],ua,True)]
            match,_=n.matching_assignment(state['ema'],owner_before,state['ids'],cfg.switch_cost)
            tr['counterfactual_matching_id'][t]=match[r]
            # Same-state refreshed matching diagnostic; rows already available in practical memory/preview arms.
            if v['preview_valid'] or (arm=='memory_matching' and block>0):compat=v['assessment_before']
            else:
                cost=np.zeros(len(COSTS),dtype=int);compat=assessment(dict(theta=theta_before,ids=state['ids']),memory_before,cost)
                cost[8]=sum(len(y) for s,(_,y) in memory_before.items() if s!=r);cost[7]=2*cost[8];tr['observer_costs'][t]+=cost
            mm,_=n.matching_assignment(compat,owner_before,state['ids'],cfg.switch_cost);tr['counterfactual_memory_matching_id'][t]=mm[r]
            tr['observer_cpu'][t]+=time.process_time()-begin
            if k+1 in n.CHECKPOINTS or k+1==cfg.block:events.append(n.evaluate(state,stream,seed,'homogeneous','v4_derived',block,k+1))
        if checkpoint and (k+1==cfg.block or state['t']==end):n.checkpoint_save(checkpoint,state,tr,events,identity)
    return state,tr,events


def summarize(stream,tr,events):
    result=old_metrics(stream,tr,events);b=stream.cfg.block
    result.update(mse_primary=float(tr['loss'][b:].mean()),cumulative_primary=float(tr['loss'][b:].sum()),
                  mse_acquisition=float(tr['loss'][b:4*b].mean()),mse_post_discovery=float(tr['loss'][4*b:].mean()))
    e=next(e for e in events if e['block']==1 and e['updates']==b)
    result.update(A_after_B=float(e['served'][0]),A_after_B_best=float(np.array(e['matrix'])[:,0].min()))
    result['A_after_B_serving_gap']=result['A_after_B']-result['A_after_B_best']
    result['zero_shot_all']=float(np.mean([e['served'][e['regime']] for e in events if e['block']>=4 and e['updates']==0]))
    return result
