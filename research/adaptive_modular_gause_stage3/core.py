"""Stage 3: intervene only on allocation timing; reuse the Stage 2 update kernel."""
import copy
from pathlib import Path
from types import FunctionType
import numpy as np
from research.adaptive_modular_gause.core import engine as s2
from research.adaptive_modular_gause.core import resources, diagnostics
from research.assignment_followup.core import load_checkpoint

n = s2.n
CFG = s2.CFG
DELTA = s2.DELTA
VERSION = 'adaptive_modular_gause_stage3_v1'
POLICIES = ('gated_continuous','gated_persistent','competence_continuous','competence_persistent','matching')
SYSTEMS = POLICIES
RULES = ('sgd','agem')
INTERVAL = 10
tapes = s2.tapes


def base_system(policy):
    return 'matching' if policy=='matching' else policy.split('_')[0]


def allocate(state, task, losses, system, uniform, force_prefix=False):
    """Stage 2 signature; only the actual allocation decision is replaced."""
    policy=POLICIES[int(state['s3_policy'])]
    quality=1/(1+losses/CFG.loss_scale)
    ema=state['ema'].copy()
    ema[:,task]=(1-CFG.ema_rate)*ema[:,task]+CFG.ema_rate*losses
    if int(state['s3_visit_task'])!=task:
        state['s3_visit_task'][...]=task;state['s3_age'][...]=0
    age=int(state['s3_age'])
    switches=0
    effective='gated' if force_prefix else system
    if effective=='matching':
        owner,_=n.matching_assignment(ema,state['owner'],state['ids'],CFG.switch_cost)
        switches=int(np.sum(owner!=state['owner']));state['owner']=owner
        cf=int(np.flatnonzero(state['ids']==owner[task])[0])
        policy_scores=quality
    elif effective=='competence':
        cf=n.choose(quality,state['ids'],uniform,True);policy_scores=quality
    elif effective=='gated':
        affinity=np.exp(state['loga'])
        scores=quality+CFG.lam*affinity[:,task]-CFG.lam*(affinity.max(axis=1)-affinity[:,task])
        eligible=np.flatnonzero(quality>=quality.max()-DELTA)
        cf=int(eligible[n.choose(scores[eligible],state['ids'][eligible],uniform,True)])
        policy_scores=scores
    else:
        raise ValueError(system)
    persistent=policy.endswith('_persistent')
    reassess=not force_prefix and (not persistent or age%INTERVAL==0)
    if force_prefix:
        winner=int(np.flatnonzero(state['ids']==0)[0])
    elif reassess:
        winner=cf
    else:
        winner=int(np.flatnonzero(state['ids']==state['s3_committed_id'])[0])
    if reassess or force_prefix:
        state['s3_committed_id'][...]=state['ids'][winner]
        state['s3_selection_quality'][...]=quality[winner]
        state['s3_selection_score'][...]=policy_scores[winner]
    shortfall=float(quality.max()-quality[winner])
    # Entries are recorded diagnostics, never inputs to the allocation rule.
    state['s3_latest'][...]=[reassess,age%INTERVAL,int(state['ids'][cf]),quality[winner],quality.max(),
        shortfall>DELTA+1e-12,max(0.,shortfall-DELTA),int(state['ids'][cf])!=int(state['ids'][winner]),
        policy_scores[winner],policy_scores[cf],policy_scores[winner]-state['s3_selection_score'],
        quality[winner]-state['s3_selection_quality']]
    state['s3_native_assignment_calls'][...]+=int(reassess)
    state['s3_diagnostic_assignment_calls'][...]+=int(not reassess)
    state['s3_age'][...]+=1
    return winner,ema,quality,switches


# Bind the exact Stage 2 Python code object to an isolated globals dictionary.
# This is dependency injection, not mutation of the Stage 2 module. Protection,
# gradients, clipping, one commit, affinity/EMA and FIFO timing remain byte-identical.
_globals=dict(s2.step.__globals__,allocate=allocate)
update_kernel=FunctionType(s2.step.__code__,_globals,'stage2_kernel_with_stage3_allocation',s2.step.__defaults__)
update_kernel.__kwdefaults__=dict(s2.step.__kwdefaults__ or {})

EXTRA=('reassess','commitment_offset','continuous_winner_id','committed_quality','maximum_quality',
       'hypothetical_gate_violation','gate_excess','continuous_disagreement','assigned_score',
       'continuous_winner_score','score_change_since_selection','quality_change_since_selection')


def new_state(seed,policy,permute=False):
    state=s2.new_state(seed,'gated',permute)
    state.update(s3_policy=np.array(POLICIES.index(policy)),s3_visit_task=np.array(-1),s3_age=np.array(0),
        s3_committed_id=np.array(-1),s3_selection_quality=np.array(0.),s3_selection_score=np.array(0.),
        s3_latest=np.zeros(len(EXTRA)),s3_native_assignment_calls=np.array(0),s3_diagnostic_assignment_calls=np.array(0))
    return state


def step(state,task,z,y,qz,qy,policy,rule,us,ua,priorities,task_order,**kwargs):
    state['s3_policy'][...]=POLICIES.index(policy)
    result,context=update_kernel(state,task,z,y,qz,qy,base_system(policy),rule,us,ua,priorities,task_order,**kwargs)
    result.update(dict(zip(EXTRA,state['s3_latest'].tolist())))
    return result,context


def new_trace(total):
    trace=s2.new_trace(total,2)
    trace.update({key:np.zeros(total) for key in EXTRA})
    return trace


def end_window(state,stream,seed,records,tape,after=None):
    window=records['open_window']
    if window is None:return
    if after is None:
        after=diagnostics.matrix(state,stream.dz,stream.dy,'gated')
        resources.count(state,observer_forward_learner_examples=2*5*CFG.diag_size)
    target=window['target'];r=window['task'];before=np.array(window['before'])
    server=s2.choose_server(state,r,tape['serving'][state['t']-1])
    first=int(np.flatnonzero(state['ids']==window['first_recipient'])[0])
    records['intervals'].append(dict(start=window['start'],end=state['t'],task=r,phase=window['phase'],
        first_recipient=window['first_recipient'],duration=state['t']-window['start'],
        before_served=window['before_served'],after_served=float(after[server,target]),
        before_best=float(before[:,target].min()),after_best=float(after[:,target].min()),
        recipient_probe_improvement=float(before[first,target]-after[first,target]),
        capability_improvement=float(before[:,target].min()-after[:,target].min()),
        served_improvement=float(window['before_served']-after[server,target]),
        started_with_switch=window['started_with_switch']))
    records['open_window']=None


def simulate(stream,policy,rule,seed,*,start=None,tape=None,diagnostics_enabled=True,
             checkpoint=None,identity=None,stop_at=None,permute=False):
    if policy not in POLICIES or rule not in RULES:raise ValueError((policy,rule))
    identity=identity or dict(version=VERSION,stream=stream.hash,policy=policy,rule=rule,seed=seed,
                             diagnostics=diagnostics_enabled,permute=permute)
    if checkpoint and Path(checkpoint).exists():
        state,trace,records,saved=load_checkpoint(checkpoint)
        if identity!=saved:raise ValueError('Checkpoint identity mismatch')
    elif start is not None:state,trace,records=copy.deepcopy(start)
    else:
        state=new_state(seed,policy,permute);trace=new_trace(stream.T)
        records=dict(evaluations=[],intervals=[],open_window=None)
    state['s3_policy'][...]=POLICIES.index(policy)
    tape=tape or tapes(seed,stream.T)
    end=stream.T if stop_at is None else min(stop_at,stream.T)
    recorded={(v['block'],v['updates']) for v in records['evaluations']}
    while state['t']<end:
        t=state['t'];block,k=divmod(t,CFG.block);task=int(stream.regimes[t]);us=tape['serving'][t]
        transition=int(state['s3_visit_task'])!=task
        offset=0 if transition else int(state['s3_age'])%INTERVAL
        phase=0 if block==0 else 1 if block<4 else 3 if stream.changed and task==0 else 2
        if diagnostics_enabled and transition and records['open_window'] is not None:
            end_window(state,stream,seed,records,tape)
        if diagnostics_enabled and k==0 and (block,0) not in recorded:
            records['evaluations'].append(diagnostics.evaluate(state,stream,seed,'gated',block,0));recorded.add((block,0))
        observed=diagnostics_enabled and (diagnostics.scheduled(t,CFG.block) or offset==0)
        if observed:
            before=diagnostics.matrix(state,stream.dz,stream.dy,'gated')
            servers=[s2.choose_server(state,r,us) for r in range(4)]
        values,context=step(state,task,stream.z[t],stream.y[t],stream.qz[t],stream.qy[t],policy,rule,us,
            tape['allocation'][t],tape['replay_priority'][t],tape['replay_task_order'][t],
            force_prefix=t<CFG.block,observe_gradient=observed)
        for key,value in values.items():trace[key][t]=value
        size=len(context['sample_ids']);trace['sample_ids'][t,:size]=context['sample_ids'];trace['sample_tasks'][t,:size]=context['sample_tasks']
        trace['phase'][t]=phase
        for dst,src in [('assignment','last'),('declared_map','owner'),('protection_map','protection'),
                        ('memory_sizes','memory_size'),('ema','ema'),('loga','loga')]:trace[dst][t]=state[src]
        if policy.startswith('gated') and t>=100 and values['reassess']:
            assert values['quality_shortfall']<=DELTA+1e-12
        after=None
        if observed:
            after=diagnostics.matrix(state,stream.dz,stream.dy,'gated')
            winner=context['winner'];targets=n.current_targets(block,stream.changed)
            unrestricted=context['before']-CFG.lr*s2.clip(context['gradient'],CFG.clip_norm)[0]
            shadow=before.copy()
            shadow[winner]=[np.mean((n.forward(unrestricted,z,context['masks'][winner])-y)**2) for z,y in zip(stream.dz,stream.dy)]
            trace['observer_valid'][t]=1;trace['diagnostic_before'][t]=before;trace['diagnostic_after'][t]=after
            trace['unrestricted_after'][t]=shadow
            trace['served_delta'][t]=[after[servers[r],targets[r]]-before[servers[r],targets[r]] for r in range(4)]
            trace['dormant_delta'][t]=trace['served_delta'][t]
            trace['capability_delta'][t]=after[:,targets].min(axis=0)-before[:,targets].min(axis=0)
            trace['recipient_delta'][t]=after[winner,targets]-before[winner,targets]
            trace['redundancy_gap'][t]=np.ptp(after[:,targets],axis=0)
            trace['unrestricted_current_after'][t]=np.mean((n.forward(unrestricted,stream.z[t],context['masks'][winner])-stream.y[t])**2)
            resources.count(state,observer_forward_learner_examples=5*5*CFG.diag_size+CFG.batch,observer_candidate_updates=1)
            if offset==0:
                records['open_window']=dict(start=t,task=task,target=targets[task],phase=phase,before=before.tolist(),
                    before_served=float(before[servers[task],targets[task]]),first_recipient=values['winner_id'],
                    started_with_switch=bool(values['recipient_switch']))
        if diagnostics_enabled and int(state['s3_age'])%INTERVAL==0:
            end_window(state,stream,seed,records,tape,after)
        if diagnostics_enabled and k+1 in n.CHECKPOINTS:
            records['evaluations'].append(diagnostics.evaluate(state,stream,seed,'gated',block,k+1))
        trace['counts'][t]=state['resource_counts']
        if checkpoint and (k+1==CFG.block or state['t']==end):n.checkpoint_save(checkpoint,state,trace,records,identity)
    return state,trace,records


def durations(trace,regimes):
    result=[];start=100
    for t in range(101,len(regimes)+1):
        if t==len(regimes) or regimes[t]!=regimes[start] or trace['winner_id'][t]!=trace['winner_id'][start]:
            result.append(dict(start=start,end=t,task=int(regimes[start]),recipient=int(trace['winner_id'][start]),duration=t-start))
            start=t
    return result


def summarize(stream,trace,records):
    result=diagnostics.summarize(stream,trace,records['evaluations'])
    after=slice(100,None);held=(trace['reassess']==0)&(np.arange(stream.T)>=100)
    run_lengths=[r['duration'] for r in durations(trace,stream.regimes)]
    result.update(reassessment_count=int(trace['reassess'][after].sum()),
        gate_violation_rate=float(trace['hypothetical_gate_violation'][after].mean()),
        mean_quality_shortfall=float(trace['quality_shortfall'][after].mean()),
        maximum_quality_shortfall=float(trace['quality_shortfall'][after].max()),
        mean_gate_excess=float(trace['gate_excess'][after].mean()),
        continuous_disagreement_rate=float(trace['continuous_disagreement'][after].mean()),
        held_disagreement_rate=float(trace['continuous_disagreement'][held].mean()) if held.any() else None,
        mean_assignment_duration=float(np.mean(run_lengths)),median_assignment_duration=float(np.median(run_lengths)),
        minimum_assignment_duration=int(min(run_lengths)),maximum_assignment_duration=int(max(run_lengths)))
    return result
