"""One M2 intervention; observer probes and shadow updates never affect learning."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
from research.neural_pilot import core as n
from research.assignment_followup.core import save, sha, load_checkpoint, family_metadata, tapes, metrics as old_metrics

ARMS=('original','gated','competence','matching')
CFG=replace(n.Config(),lr=.1,lam=1.5,switch_cost=.03,fixed_map=n.FIRST_FIT)
DELTA=.05
VERSION='quality_gate_v1'
PHASES={0:'shared_A',1:'new_task',2:'unchanged_return',3:'changed_return'}


def select_environments():
    groups={g:[] for g in ('0011','0101','0110')};inspected=[]
    for seed in range(14001,14101):
        family,group=family_metadata(seed);chosen=len(groups[group])<2
        row=dict(seed=seed,family=family,group=group,selected=chosen);inspected.append(row)
        if chosen:groups[group].append(row)
        if all(len(v)==2 for v in groups.values()):break
    if not all(len(v)==2 for v in groups.values()):raise RuntimeError('Predetermined strata not filled')
    return dict(procedure='ascending 14001..14100; first two per grouping; metadata only',inspected=inspected,
                environments=sorted(sum(groups.values(),[]),key=lambda e:e['seed']))


def choices(q,loga,r,ids,u,lam=1.5,delta=DELTA):
    if delta<0 or not np.isfinite(q).all():raise ValueError('Finite qualities and nonnegative delta required')
    affinity=np.exp(loga);scores=q+lam*affinity[:,r]-lam*(affinity.max(axis=1)-affinity[:,r])
    eligible=q>=q.max()-delta;indices=np.flatnonzero(eligible)
    assert len(indices)>0
    return {'scores':scores,'eligible':eligible,
            'original':n.choose(scores,ids,u,True),'competence':n.choose(q,ids,u,True),
            'gated':int(indices[n.choose(scores[indices],np.asarray(ids)[indices],u,True)])}


def step(state,r,z,y,qz,qy,arm,cfg,us,ua,force_id=None):
    masks=n.masks(state,'homogeneous','v4_derived')
    server=n.choose_server(state,r,us)
    predictions,caches=n.predictions(state,z,masks)
    losses=np.mean((predictions-y[:,None])**2,axis=0);q=1/(1+losses/cfg.loss_scale)
    tie=state['ema'][:,r]==state['ema'][:,r].min()
    decision=choices(q,state['loga'],r,state['ids'],ua,cfg.lam)
    new_ema=state['ema'].copy();new_ema[:,r]=(1-cfg.ema_rate)*state['ema'][:,r]+cfg.ema_rate*losses
    map_switches=0
    if force_id is not None:winner=int(np.flatnonzero(state['ids']==force_id)[0])
    elif arm=='matching':
        owner,_=n.matching_assignment(new_ema,state['owner'],state['ids'],cfg.switch_cost)
        map_switches=int(np.sum(owner!=state['owner']));state['owner']=owner
        winner=int(np.flatnonzero(state['ids']==owner[r])[0])
    else:winner=decision[arm]
    gradient=n.gradient(state['theta'][winner],z,y,masks[winner],caches[winner])
    norm=float(np.linalg.norm(gradient));clipped=norm>cfg.clip_norm
    if clipped:gradient*=cfg.clip_norm/norm
    state['theta'][winner]-=cfg.lr*gradient
    qloss=float(np.mean((n.forward(state['theta'][winner],qz,masks[winner])-qy)**2))
    qpost=1/(1+qloss/cfg.loss_scale)
    if arm in ('original','gated') or force_id is not None:
        state['loga'][winner,r]+=cfg.eta*qpost;state['loga'][winner]-=n._logsumexp(state['loga'][winner])
    identity=int(state['ids'][winner]);prior=int(state['last'][r])
    state['last'][r]=identity;state['counts'][winner,r]+=1;state['seen'][r]+=1
    state['ema']=new_ema;state['t']+=1
    return dict(loss=float(losses[server]),all_loss=losses,scores=decision['scores'],quality=q,
                winner_id=identity,server_id=int(state['ids'][server]),q_post=qpost,grad_norm=norm,clipped=int(clipped),
                tie_count=int(tie.sum()),tie_expected_loss=float(losses[tie].mean()),map_switches=map_switches,
                recipient_switch=int(prior>=0 and prior!=identity),eligibility=decision['eligible'],
                original_id=int(state['ids'][decision['original']]),competence_id=int(state['ids'][decision['competence']]),
                gated_id=int(state['ids'][decision['gated']]),quality_shortfall=float(q.max()-q[winner]))


class NoiseProbes:
    def __init__(self,stream):
        cfg=stream.cfg;self.z=np.empty((2,stream.T,cfg.batch,12));self.y=np.empty((2,stream.T,cfg.batch))
        for replica in range(2):
            x=n.rng(stream.seed,4100+replica).normal(size=(stream.T,cfg.batch,8))
            noise=cfg.noise*n.rng(stream.seed,4200+replica).normal(size=(stream.T,cfg.batch))
            for t,r in enumerate(stream.regimes):
                target=4 if stream.changed and t>=4*cfg.block and r==0 else r
                self.z[replica,t]=n.with_label(x[t],r)
                self.y[replica,t]=n.normalized_target(x[t],stream.directions[target],stream.target_family[target])+noise[t]
        digest=hashlib.sha256()
        for value in (self.z,self.y):digest.update(value.tobytes());value.flags.writeable=False
        self.hash=digest.hexdigest()


def phase(block,changed):
    return 0 if block==0 else 1 if block<4 else 3 if changed and n.SCHEDULE[block]==0 else 2


def incumbent(trace,block,block_size):
    r=n.SCHEDULE[block];previous=[b for b in range(block) if n.SCHEDULE[b]==r]
    if not previous:return -1
    end=(previous[-1]+1)*block_size;window=min(50,block_size)
    ids=trace['winner_id'][end-window:end];values,counts=np.unique(ids,return_counts=True)
    tied=set(values[counts==counts.max()]);return next(int(i) for i in ids[::-1] if i in tied)


def new_trace(stream):
    trace=n.new_trace(stream);T=stream.T
    trace.update({k:np.zeros(T,dtype=int) for k in ('phase','original_id','competence_id','gated_id','incumbent',
                                                  'incumbent_excluded','shadow_applicable','shadow_clipped')})
    trace.update({k:np.zeros(T) for k in ('quality_shortfall','shadow_grad_norm','actual_current_best_delta','shadow_current_best_delta')})
    trace.update(quality=np.zeros((T,2)),eligibility=np.zeros((T,2),dtype=bool),
                 noise_quality=np.zeros((T,2,2)),noise_eligibility=np.zeros((T,2,2),dtype=bool),
                 noise_gated_id=np.zeros((T,2),dtype=int),shadow_after=np.zeros((T,2,5)),shadow_delta=np.zeros((T,4)))
    return trace


def simulate(stream,arm,seed,cfg=CFG,*,start=None,noise=None,checkpoint=None,identity=None,
             stop_at=None,diagnostics=True,shadow=True,permute=False):
    identity=json.loads(json.dumps(identity or dict(version=VERSION,stream=stream.hash,arm=arm,seed=seed,
                                                    diagnostics=diagnostics,shadow=shadow,permute=permute),sort_keys=True))
    if checkpoint and Path(checkpoint).exists():
        state,trace,events,saved=load_checkpoint(checkpoint)
        if saved!=identity:raise ValueError('checkpoint identity mismatch')
    elif start is not None:state,trace,events=copy.deepcopy(start)
    else:
        state=n.new_state(seed,'homogeneous','v4_derived',cfg,permute)
        trace=new_trace(stream);events=[]
    tape=tapes(seed,stream.T);noise=noise or (NoiseProbes(stream) if diagnostics else None)
    recorded={(e['block'],e['updates']) for e in events}
    end=stream.T if stop_at is None else min(stop_at,stream.T)
    while state['t']<end:
        t=state['t'];block,k=divmod(t,cfg.block);r=int(stream.regimes[t]);us=tape['serving'][t];ua=tape['allocation'][t]
        if diagnostics and k==0 and (block,0) not in recorded:
            events.append(n.evaluate(state,stream,seed,'homogeneous','v4_derived',block,0));recorded.add((block,0))
        inc=incumbent(trace,block,cfg.block)
        if diagnostics:
            before=n.competence_matrix(state,stream.dz,stream.dy,'homogeneous','v4_derived')
            servers=[n.choose_server(state,s,us) for s in range(4)]
            theta_before=state['theta'].copy();loga_before=state['loga'].copy()
            for rep in range(2):
                pred,_=n.predictions(state,noise.z[rep,t],n.masks(state,'homogeneous','v4_derived'))
                qrep=1/(1+np.mean((pred-noise.y[rep,t,:,None])**2,axis=0)/cfg.loss_scale)
                dec=choices(qrep,loga_before,r,state['ids'],ua,cfg.lam)
                trace['noise_quality'][t,rep]=qrep;trace['noise_eligibility'][t,rep]=dec['eligible']
                trace['noise_gated_id'][t,rep]=int(state['ids'][dec['gated']])
        v=step(state,r,stream.z[t],stream.y[t],stream.qz[t],stream.qy[t],arm,cfg,us,ua,force_id=0 if block==0 else None)
        for name,value in v.items():trace[name][t]=value
        trace['phase'][t]=phase(block,stream.changed);trace['incumbent'][t]=inc
        trace['incumbent_excluded'][t]=int(inc>=0 and not v['eligibility'][int(np.flatnonzero(state['ids']==inc)[0])])
        trace['assignment'][t]=state['last'];trace['declared_map'][t]=state['owner']
        trace['ema'][t]=state['ema'];trace['loga'][t]=state['loga']
        if arm=='gated' and block>0:assert v['quality_shortfall']<=DELTA+1e-12
        if diagnostics:
            after=n.competence_matrix(state,stream.dz,stream.dy,'homogeneous','v4_derived')
            trace['diagnostic_before'][t]=before;trace['diagnostic_after'][t]=after
            targets=n.current_targets(block,stream.changed)
            trace['dormant_delta'][t]=[after[servers[s],targets[s]]-before[servers[s],targets[s]] for s in range(4)]
            trace['actual_current_best_delta'][t]=after[:,targets[r]].min()-before[:,targets[r]].min()
            if shadow and arm=='gated' and block>0 and v['winner_id']!=v['original_id']:
                index=int(np.flatnonzero(state['ids']==v['original_id'])[0])
                mask=n.activation_mask('homogeneous',False,int(state['ids'][index]))
                grad=n.gradient(theta_before[index],stream.z[t],stream.y[t],mask)
                norm=float(np.linalg.norm(grad));clip=norm>cfg.clip_norm
                if clip:grad*=cfg.clip_norm/norm
                alternative=dict(state,theta=theta_before.copy());alternative['theta'][index]-=cfg.lr*grad
                alt=n.competence_matrix(alternative,stream.dz,stream.dy,'homogeneous','v4_derived')
                trace['shadow_applicable'][t]=1;trace['shadow_grad_norm'][t]=norm;trace['shadow_clipped'][t]=int(clip)
                trace['shadow_after'][t]=alt
                trace['shadow_delta'][t]=[alt[servers[s],targets[s]]-before[servers[s],targets[s]] for s in range(4)]
                trace['shadow_current_best_delta'][t]=alt[:,targets[r]].min()-before[:,targets[r]].min()
            if k+1 in n.CHECKPOINTS or k+1==cfg.block:
                events.append(n.evaluate(state,stream,seed,'homogeneous','v4_derived',block,k+1))
        if checkpoint and (k+1==cfg.block or state['t']==end):n.checkpoint_save(checkpoint,state,trace,events,identity)
    return state,trace,events


def summarize(stream,trace,events):
    result=old_metrics(stream,trace,events);block=stream.cfg.block
    result.update(mse_primary=float(trace['loss'][block:].mean()),cumulative_primary=float(trace['loss'][block:].sum()),
                  mse_acquisition=float(trace['loss'][block:4*block].mean()),
                  mse_post_discovery=float(trace['loss'][4*block:].mean()))
    afterB=next(e for e in events if e['block']==1 and e['updates']==block)
    result['A_after_B']=float(afterB['served'][0]);result['A_after_B_best']=float(np.asarray(afterB['matrix'])[:,0].min())
    result['A_after_B_serving_gap']=result['A_after_B']-result['A_after_B_best']
    returns=[e for e in events if e['block']>=4 and e['updates']==0]
    result['zero_shot_all']=float(np.mean([e['served'][e['regime']] for e in returns]))
    result['shadow_updates']=int(trace['shadow_applicable'].sum())
    return result
