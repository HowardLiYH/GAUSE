"""Locked outcome and allocation diagnostics; no selection/tuning of policies."""
import gzip,json
from collections import Counter
import numpy as np
from research.assignment_followup.core import load_checkpoint,family_metadata
from .common import jsonlines

ORIGINAL_GUARDS=('A_after_B','A_after_B_best','zero_shot_unchanged','zero_shot_unchanged_best','dormant_after_A','dormant_after_A_best')
CAL_GROUPS=('A0_after_B','A0_after_A1','BCD_after_A1','A0_before_return1','A0_before_return2','A1_before_return','BCD_before_returns','final_A0','final_A1','final_BCD')
CAL_GUARDS=tuple(k+suffix for k in CAL_GROUPS for suffix in ('','_best'))

def runs_of(values):
    out=[];start=0
    for j in range(1,len(values)+1):
        if j==len(values) or values[j]!=values[start]:out.append((values[start],j-start,start));start=j
    return out

def load_run(path):
    summary=json.loads((path/'summary.json').read_text());i=summary['identity'];family=i['family']
    with gzip.open(path/'curves.json.gz','rt') as f:curves=json.load(f)
    if family=='original':
        state,tr,events,_=load_checkpoint(path/'checkpoint.npz')
        owners=tr['declared_map'];w=tr['winner_id'];server=tr['server_id'];loss=tr['loss'];protected=tr['protection_map']
        tasks=np.repeat([0,1,2,3,0,1,2,3,0],100);caps=tasks.copy()
        if i['condition']=='changed':caps[(np.arange(900)>=400)&(tasks==0)]=4
        gradient=tr['grad_norm'];energy=tr['energy'];projected=tr['projected']
        best_batch=tr['all_loss'].min(axis=1)
    else:
        rr=list(jsonlines(path/'trace.jsonl.gz'))
        owners=np.array([x['owner'] for x in rr]);w=np.array([x['winner'] for x in rr]);server=np.array([x['server'] for x in rr]);loss=np.array([x['served_loss'] for x in rr]);protected=np.array([x['protection'] for x in rr])
        caps=np.array([x['capability'] for x in rr]);tasks=np.where(caps==4,0,caps)
        gradient=np.array([x['gradient_norm'] for x in rr]);dn=np.array([x['direction_norm'] for x in rr]);energy=np.divide(dn**2,gradient**2,out=np.zeros_like(dn),where=gradient>0)
        projected=np.array([x['projected'] for x in rr]);best_batch=np.array([x['training_losses'] for x in rr]).min(axis=1)
    return summary,curves,dict(owners=owners,winner=w,server=server,loss=loss,protection=protected,tasks=tasks,caps=caps,gradient=gradient,energy=energy,projected=projected,best_batch=best_batch)

def summarize(path):
    summary,curves,tr=load_run(path);identity=summary['identity'];family=identity['family'];T=len(tr['winner']);cut=100
    m=dict(summary['metrics']);m['mse_primary']=float(tr['loss'][cut:].mean());m['mse_total']=float(tr['loss'].mean())
    m['population_best_minibatch']=float(tr['best_batch'][cut:].mean());m['minibatch_serving_gap']=m['mse_primary']-m['population_best_minibatch']
    if family=='calibration':
        table={(x['visit'],x['updates']):x for x in curves}
        def val(v,u,s,kind):return float(np.mean(np.asarray(table[v,u][kind])[s]))
        for suffix,kind in (('','served'),('_best','best')):
            m['A0_after_B'+suffix]=val(1,100,0,kind);m['A0_after_A1'+suffix]=val(4,100,0,kind)
            m['BCD_after_A1'+suffix]=val(4,100,[1,2,3],kind)
            m['A0_before_return1'+suffix]=val(6,0,0,kind);m['A0_before_return2'+suffix]=val(10,0,0,kind)
            m['A1_before_return'+suffix]=val(9,0,4,kind)
            m['BCD_before_returns'+suffix]=float(np.mean([val(v,0,s,kind) for v,s in ((5,1),(7,2),(8,3),(11,1))]))
            m['final_A0'+suffix]=val(11,100,0,kind);m['final_A1'+suffix]=val(11,100,4,kind);m['final_BCD'+suffix]=val(11,100,[1,2,3],kind)
    owners=tr['owners'][cut:];w=tr['winner'][cut:];servers=tr['server'][cut:];n0=np.sum(owners==0,axis=1)
    episodes=[]
    for count,length,start in runs_of(n0.tolist()):episodes.append(dict(**identity,kind='ownership_count',label=f'{count}/{4-count}',start=start+cut,duration=length))
    for mapping,length,start in runs_of([tuple(x) for x in owners]):episodes.append(dict(**identity,kind='exact_map',label=''.join(map(str,mapping)),start=start+cut,duration=length))
    for count in range(5):
        key=f'ownership_{count}_{4-count}';lengths=[e['duration'] for e in episodes if e['kind']=='ownership_count' and e['label']==f'{count}/{4-count}']
        m[key+'_fraction']=float(np.mean(n0==count));m[key+'_max_duration']=max(lengths,default=0);m[key+'_episodes']=len(lengths)
    m['map_change_events']=int(np.any(owners[1:]!=owners[:-1],axis=1).sum());m['changed_parent_owners']=int(np.sum(owners[1:]!=owners[:-1]))
    same_visit=tr['tasks'][cut+1:]==tr['tasks'][cut:-1]
    m['within_visit_recipient_switches']=int(np.sum((w[1:]!=w[:-1])&same_visit))
    m['projection_fraction']=float(tr['projected'][cut:].mean());valid=tr['gradient'][cut:]>0
    m['mean_retained_gradient_energy']=float(tr['energy'][cut:][valid].mean()) if valid.any() else None
    for expert in (0,1):
        m[f'expert{expert}_updates_all']=int(np.sum(tr['winner']==expert));m[f'expert{expert}_updates_post']=int(np.sum(w==expert))
        m[f'expert{expert}_update_fraction']=float(np.mean(w==expert));m[f'expert{expert}_serve_fraction']=float(np.mean(servers==expert))
        idle=[length for is_idle,length,start in runs_of((w!=expert).tolist()) if is_idle]
        m[f'expert{expert}_longest_no_update']=max(idle,default=0);m[f'expert{expert}_never_updated_post']=bool(not np.any(w==expert))
        m[f'expert{expert}_mean_protected_members']=float(np.mean(np.sum(tr['protection'][cut:]==expert,axis=1)))
        m[f'expert{expert}_serves_while_zero_owner']=int(np.sum((servers==expert)&np.all(owners!=expert,axis=1)))
    if family=='original':
        fam,_=family_metadata(identity['environment'])
        m['generator_pairing_map_fraction']=float(np.mean([all((map_[a]==map_[b])==(fam[a]==fam[b]) for a in range(4) for b in range(4)) for map_ in owners]))
    else:m['ABC_same_D_other_fraction']=float(np.mean((owners[:,0]==owners[:,1])&(owners[:,1]==owners[:,2])&(owners[:,0]!=owners[:,3])))
    visits=T//100;lookup={(x['visit'],x['updates']):x for x in curves};acquisition=[];coverage=[];version=[];seen=set();first_acquired=set();ever_acquired=set();best_before={};zeros=np.array(summary['zero_reference'])
    for visit in range(visits):
        before=lookup[visit,0];after=lookup[visit,100];s=before['capability'];initial=visit*100;counts=np.bincount(tr['winner'][:initial],minlength=2);within=np.bincount(tr['winner'][initial:initial+100],minlength=2)
        for expert in (0,1):
            start=float(np.array(before['losses'])[expert,s]);end=float(np.array(after['losses'])[expert,s])
            acquisition.append(dict(**identity,visit=visit,capability=s,expert=expert,prior_commits=int(counts[expert]),previously_undertrained=bool(counts[expert]<50),commits_in_visit=int(within[expert]),start_loss=start,end_loss=end,progress=start-end))
            if within[expert]==0:assert abs(start-end)<1e-12
        recurrence=s in seen
        version.append(dict(**identity,visit=visit,capability=s,recurrence=recurrence,zero_shot_served=before['served'][s],zero_shot_best=before['best'][s],end_served=after['served'][s],end_best=after['best'][s],
            progress_best=before['best'][s]-after['best'][s],recurrence_forgetting=None if s not in best_before else before['best'][s]-best_before[s]))
        if not recurrence and after['best'][s]<=.5*zeros[s]:first_acquired.add(s)
        seen.add(s)
        for cap in seen:
            if after['best'][cap]<=.5*zeros[cap]:ever_acquired.add(cap)
        retained_first=[s for s in first_acquired if after['best'][s]<=.5*zeros[s]];retained_ever=[s for s in ever_acquired if after['best'][s]<=.5*zeros[s]]
        for cap in sorted(seen):
            prev=best_before.get(cap)
            coverage.append(dict(**identity,visit=visit,capability=cap,current=cap==s,first_visit_acquired=cap in first_acquired,ever_acquired=cap in ever_acquired,
              adequate_now=bool(after['best'][cap]<=.5*zeros[cap]),zero_reference=float(zeros[cap]),best=after['best'][cap],served=after['served'][cap],
              forgetting=None if prev is None else after['best'][cap]-prev,
              expert0_adequate=bool(after['losses'][0][cap]<=.5*zeros[cap]),expert1_adequate=bool(after['losses'][1][cap]<=.5*zeros[cap])))
            best_before[cap]=min(best_before.get(cap,float('inf')),after['best'][cap])
        if visit==visits-1:
            m['first_visit_acquired_count']=len(first_acquired);m['final_retained_first_count']=len(retained_first)
            m['ever_acquired_count']=len(ever_acquired);m['final_retained_ever_count']=len(retained_ever)
    return dict(identity=identity,metrics=m,resources=summary['resources'],cpu_seconds=summary['cpu_seconds']),episodes,acquisition,coverage,version,curves
