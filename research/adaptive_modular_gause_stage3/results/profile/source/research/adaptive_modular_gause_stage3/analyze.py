"""Locked Stage 3 contrasts and diagnostics; no parameter selection."""
import csv
import json
import numpy as np
from scipy.stats import t as student
from research.assignment_followup.core import load_checkpoint
from .study import HERE, BASE, PLAN, save, e

PAIRS=(('A','gated_persistent','gated_continuous'),('B','competence_persistent','competence_continuous'),
       ('C','gated_persistent','competence_persistent'),('D','gated_persistent','matching'))
LABELS=dict(gated_continuous='G-cont',gated_persistent='G-hold',competence_continuous='C-cont',
            competence_persistent='C-hold',matching='Matching')


def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)


def interval(values):
    v=np.array(values,float);assert len(v)==12 and np.isfinite(v).all()
    mean=float(v.mean());se=float(v.std(ddof=1)/np.sqrt(12));h=float(student.ppf(.975,11)*se)
    return dict(mean=mean,ci_low=mean-h,ci_high=mean+h,p=float(2*student.sf(abs(mean/se),11)) if se else (1. if mean==0 else 0.))


def holm(rows):
    maximum=0.
    for rank,index in enumerate(sorted(range(len(rows)),key=lambda j:rows[j]['p'])):
        maximum=max(maximum,min(1.,(len(rows)-rank)*rows[index]['p']));rows[index]['p_holm']=maximum


def environment_summaries(rows):
    buckets={}
    for row in rows:
        i=row['identity'];key=(i['condition'],i['environment']['seed'],i['system'],i['rule'])
        buckets.setdefault(key,[]).append(row)
    result=[]
    for (condition,env,system,rule),items in sorted(buckets.items()):
        assert len(items)==2 and len({x['identity']['initialization'] for x in items})==2
        value=dict(condition=condition,environment=env,group=items[0]['identity']['environment']['group'],system=system,rule=rule)
        for key in items[0]['metrics']:
            values=[x['metrics'][key] for x in items]
            value[key]=float(np.mean(values)) if all(v is not None for v in values) else None
        result.append(value)
    return result


def contrasts(summaries):
    lookup={(r['condition'],r['environment'],r['system'],r['rule']):r for r in summaries}
    envs=sorted({r['environment'] for r in summaries});rows=[];effects=[];guards=[]
    for condition in PLAN['conditions']:
        for rule in e.RULES:
            for letter,candidate,reference in PAIRS:
                values=[];groups={};guard=True
                name=f'{candidate}+{rule} vs {reference}+{rule}'
                for env in envs:
                    a=lookup[condition,env,candidate,rule];b=lookup[condition,env,reference,rule]
                    relative=(a['mse_primary']-b['mse_primary'])/b['mse_primary'];values.append(relative)
                    groups.setdefault(a['group'],[]).append(relative)
                    effects.append(dict(condition=condition,rule=rule,contrast=letter,comparison=name,environment=env,
                        group=a['group'],relative_effect=relative,absolute_effect=a['mse_primary']-b['mse_primary'],
                        candidate_mse=a['mse_primary'],reference_mse=b['mse_primary']))
                    for metric in PLAN['protected_metrics']:
                        allowed=max(.01,.1*b[metric]);difference=a[metric]-b[metric];ok=difference<=allowed+1e-12;guard &= ok
                        guards.append(dict(condition=condition,rule=rule,comparison=name,environment=env,metric=metric,
                            difference=difference,allowed_degradation=allowed,passed=ok))
                rows.append(dict(condition=condition,rule=rule,contrast=letter,comparison=name,candidate_system=candidate,
                    reference_system=reference,**interval(values),benefiting_environments=sum(v<0 for v in values),
                    all_strata_benefit=all(np.mean(v)<0 for v in groups.values()),retention_guard_passed=bool(guard)))
    assert len(rows)==16;holm(rows)
    for row in rows:
        row['strong_prediction_benefit']=bool(row['mean']<=-.10 and row['ci_high']<0 and row['p_holm']<.05 and
            row['benefiting_environments']>=8 and row['all_strata_benefit'] and row['retention_guard_passed'])
    interactions=[]
    for condition in PLAN['conditions']:
        for family in ('gated','competence'):
            values=[]
            for env in envs:
                value=lambda policy,rule:lookup[condition,env,policy,rule]['mse_primary']
                values.append((value(family+'_persistent','agem')-value(family+'_continuous','agem'))-
                              (value(family+'_persistent','sgd')-value(family+'_continuous','sgd')))
            interactions.append(dict(condition=condition,family=family,**interval(values),effects=json.dumps(values)))
    holm(interactions)
    return rows,effects,guards,interactions


def figures(runs,envrows,comparisons,effects,interactions,recovery,traces):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    out=HERE/'figures';out.mkdir(exist_ok=True)
    arms=[(s,u) for s in e.POLICIES for u in e.RULES];labels=[LABELS[s]+'\n'+u for s,u in arms];colors=plt.get_cmap('tab10')
    def savefig(fig,name):
        fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    def mean(condition,metric):
        return [np.mean([r[metric] for r in envrows if r['condition']==condition and (r['system'],r['rule'])==arm]) for arm in arms]
    fig,axes=plt.subplots(2,2,figsize=(15,9))
    for j,condition in enumerate(PLAN['conditions']):
        for k,arm in enumerate(arms):
            selected=[traces[r['run_id']] for r in runs if r['identity']['condition']==condition and
                      (r['identity']['system'],r['identity']['rule'])==arm]
            axes[0,j].plot(np.arange(900),np.cumsum(np.mean(selected,axis=0)),label='/'.join([LABELS[arm[0]],arm[1]]),color=colors(k//2),ls='-' if k%2==0 else '--')
        axes[0,j].set(title=condition+': cumulative online loss',xlabel='Round',ylabel='Cumulative MSE');axes[0,j].axvline(100,color='gray',lw=.7)
        axes[1,j].bar(range(10),mean(condition,'mse_acquisition'));axes[1,j].set(title='B/C/D acquisition',ylabel='Pre-update MSE')
        axes[1,j].set_xticks(range(10),labels,rotation=45,ha='right')
    axes[0,0].legend(ncol=2,fontsize=7);savefig(fig,'01_prediction_and_acquisition')
    fig,axes=plt.subplots(1,2,figsize=(15,6))
    for j,condition in enumerate(PLAN['conditions']):
        rows=[r for r in comparisons if r['condition']==condition]
        means=np.array([r['mean'] for r in rows])*100
        axes[j].errorbar(means,range(8),xerr=[means-100*np.array([r['ci_low'] for r in rows]),100*np.array([r['ci_high'] for r in rows])-means],fmt='o',capsize=3)
        axes[j].set_yticks(range(8),[r['contrast']+' / '+r['rule'] for r in rows]);axes[j].axvline(0,color='gray',lw=.7);axes[j].axvline(-10,color='green',ls=':',lw=.7)
        axes[j].set(title=condition,xlabel='Paired relative MSE effect (%) / unadjusted 95% CI')
    savefig(fig,'02_primary_contrasts')
    fig,axes=plt.subplots(4,2,figsize=(15,12),sharey=True)
    for i,(letter,cs,bs) in enumerate(PAIRS):
        for j,condition in enumerate(PLAN['conditions']):
            for offset,rule in [(-.12,'sgd'),(.12,'agem')]:
                rows=sorted([r for r in effects if r['condition']==condition and r['contrast']==letter and r['rule']==rule],key=lambda r:r['environment'])
                axes[i,j].scatter(np.arange(12)+offset,[100*r['relative_effect'] for r in rows],label=rule,s=17)
                axes[i,j].set_xticks(range(12),[str(r['environment'])[-2:]+'\n'+r['group'] for r in rows],fontsize=6)
            axes[i,j].axhline(0,color='gray',lw=.7);axes[i,j].axhline(-10,color='green',ls=':',lw=.7)
            axes[i,j].set(title=f'{letter}: {LABELS[cs]} vs {LABELS[bs]} / {condition}',ylabel='Relative effect (%)')
    axes[0,0].legend();savefig(fig,'03_environment_effects')
    fig,axes=plt.subplots(3,2,figsize=(15,12))
    for i,metric in enumerate(['A_after_B','zero_shot_unchanged','dormant_after_A']):
        for j,condition in enumerate(PLAN['conditions']):
            axes[i,j].bar(np.arange(10)-.18,mean(condition,metric),.36,label='Served')
            axes[i,j].bar(np.arange(10)+.18,mean(condition,metric+'_best'),.36,label='Best task-average expert')
            axes[i,j].set(title=condition+': '+metric.replace('_',' '),ylabel='Probe MSE');axes[i,j].set_xticks(range(10),labels,rotation=45,ha='right')
    axes[0,0].legend();savefig(fig,'04_retention_and_capability')
    fig,axes=plt.subplots(2,2,figsize=(15,9))
    for ax,metric in zip(axes.flat,['within_visit_switches','mean_assignment_duration','gate_violation_rate','continuous_disagreement_rate']):
        for j,condition in enumerate(PLAN['conditions']):ax.bar(np.arange(10)+(j-.5)*.36,mean(condition,metric),.36,label=condition)
        ax.set(title=metric.replace('_',' '));ax.set_xticks(range(10),labels,rotation=45,ha='right')
    axes[0,0].legend();savefig(fig,'05_stability_and_commitment_cost')
    fig,axes=plt.subplots(1,2,figsize=(15,5))
    for j,condition in enumerate(PLAN['conditions']):
        for k,arm in enumerate(arms):
            curve=[np.mean([r['current_served'] for r in recovery if r['condition']==condition and
                (r['system'],r['rule'])==arm and r['block']==4 and r['updates']==u]) for u in e.n.CHECKPOINTS]
            axes[j].plot(e.n.CHECKPOINTS,curve,color=colors(k//2),ls='-' if k%2==0 else '--',label='/'.join([LABELS[arm[0]],arm[1]]))
        axes[j].set(title='First A return: '+condition,xlabel='Updates',ylabel='Current-target probe MSE')
    axes[0,0].legend(ncol=2,fontsize=7);savefig(fig,'06_recovery')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for j,condition in enumerate(PLAN['conditions']):
        rows=[r for r in interactions if r['condition']==condition]
        axes[j].errorbar(range(2),[r['mean'] for r in rows],yerr=[[r['mean']-r['ci_low'] for r in rows],[r['ci_high']-r['mean'] for r in rows]],fmt='o',capsize=4)
        axes[j].set_xticks(range(2),[r['family'] for r in rows]);axes[j].axhline(0,color='gray',lw=.7)
        axes[j].set(title=condition,ylabel='Persistence × A-GEM interaction (absolute MSE)')
    savefig(fig,'07_interactions')
    fig,axes=plt.subplots(1,3,figsize=(18,5))
    for ax,key,title in zip(axes,['native_assignment_calls','learning_backward_examples','amortized_simulation_cpu_seconds'],
            ['Native assignment decisions (prefix forced)','Training gradient examples','CPU seconds including observers and storage']):
        values=[np.mean([r['resources'][key] for r in runs if (r['identity']['system'],r['identity']['rule'])==arm]) for arm in arms]
        ax.bar(range(10),values);ax.set_title(title,fontsize=9);ax.set_xticks(range(10),labels,rotation=45,ha='right')
    savefig(fig,'08_resources')


def main():
    runs=[json.loads(x) for x in (BASE/'reporting/runs.jsonl').read_text().splitlines()];assert len(runs)==480
    out=BASE/'analysis';envrows=environment_summaries(runs)
    comparisons,effects,guards,interactions=contrasts(envrows)
    for name,rows in [('environment_summaries',envrows),('comparisons',comparisons),('paired_effects',effects),('retention_guards',guards),('interactions',interactions)]:write_csv(out/(name+'.csv'),rows)
    aggregated=[]
    for condition in PLAN['conditions']:
        for policy in e.POLICIES:
            for rule in e.RULES:
                selected=[r for r in envrows if (r['condition'],r['system'],r['rule'])==(condition,policy,rule)]
                aggregated.append(dict(condition=condition,system=policy,rule=rule,**{k:float(np.mean([r[k] for r in selected])) for k in selected[0]
                    if k not in ('condition','environment','group','system','rule') and all(r[k] is not None for r in selected)}))
    write_csv(out/'aggregate_metrics.csv',aggregated)
    recovery=[];windows=[];durations=[];phase_rows=[];traces={}
    for row in runs:
        state,trace,records,_=load_checkpoint(BASE/'reporting/runs'/row['run_id']/'checkpoint.npz')
        i=row['identity'];common={k:i[k] for k in ('condition','system','rule','initialization')};common['environment']=i['environment']['seed']
        traces[row['run_id']]=trace['loss']
        for ev in records['evaluations']:
            matrix=np.array(ev['matrix']);r=ev['regime'];server=ev['identities'].index(ev['servers'][0])
            recovery.append(dict(common,block=ev['block'],updates=ev['updates'],task=r,current_served=ev['served'][r],
                current_best=float(matrix[:,ev['targets'][r]].min()),original_A_served=float(matrix[server,0]),original_A_best=float(matrix[:,0].min())))
        for window in records['intervals']:
            a,b=window['start'],window['end']
            windows.append(dict(common,**window,within_visit_switches=int(trace['within_visit_switch'][a:b].sum()),
                mean_online_mse=float(trace['loss'][a:b].mean()),gate_violations=int(trace['hypothetical_gate_violation'][a:b].sum())))
        for record in e.durations(trace,np.repeat(e.n.SCHEDULE,100)):durations.append(dict(common,**record))
        for phase in (0,1,2,3):
            mask=trace['phase']==phase
            if not mask.any():continue
            paired=mask&trace['gradient_pair_valid'].astype(bool);obs=mask&trace['observer_valid'].astype(bool)
            phase_rows.append(dict(common,phase=phase,steps=int(mask.sum()),observations=int(obs.sum()),
                reassessments=int(trace['reassess'][mask].sum()),gate_violation_rate=float(trace['hypothetical_gate_violation'][mask].mean()),
                continuous_disagreement_rate=float(trace['continuous_disagreement'][mask].mean()),
                mean_shortfall=float(trace['quality_shortfall'][mask].mean()),within_switches=int(trace['within_visit_switch'][mask].sum()),
                conflict_rate=float(trace['conflict'][paired].mean()) if paired.any() else None,
                energy_retained=float(trace['energy'][mask].mean()),projection_rate=float(trace['projected'][mask].mean()),
                current_progress=float(trace['current_progress'][mask].mean())))
    for name,rows in [('recovery',recovery),('commitment_windows',windows),('assignment_durations',durations),('diagnostics_by_phase',phase_rows),
        ('resources',[dict(run_id=r['run_id'],system=r['identity']['system'],rule=r['identity']['rule'],condition=r['identity']['condition'],**r['resources']) for r in runs])]:write_csv(out/(name+'.csv'),rows)
    figures(runs,envrows,comparisons,effects,interactions,recovery,traces)
    summary=dict(trajectories=480,independent_environments=12,primary_family=16,interaction_family=4,
                 strong_benefits=[r for r in comparisons if r['strong_prediction_benefit']],aggregates=aggregated,comparisons=comparisons,interactions=interactions)
    save(out/'summary.json',summary)
    print(json.dumps(dict(strong_benefits=[(r['condition'],r['comparison']) for r in summary['strong_benefits']]),indent=2))


if __name__=='__main__':main()
