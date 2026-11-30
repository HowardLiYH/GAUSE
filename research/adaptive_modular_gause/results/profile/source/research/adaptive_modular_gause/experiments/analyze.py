"""Prespecified environment-level contrasts and scientific figures; no tuning."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t as student
from research.assignment_followup.core import save, load_checkpoint
from .stage2_protection import HERE, BASE, PLAN, e


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def interval(values):
    v=np.asarray(values,dtype=float)
    assert len(v)==6 and np.isfinite(v).all()
    mean=float(v.mean());se=float(v.std(ddof=1)/np.sqrt(len(v)))
    radius=float(student.ppf(.975,5)*se)
    p=float(2*student.sf(abs(mean/se),5)) if se else (1. if mean==0 else 0.)
    return dict(mean=mean,ci_low=mean-radius,ci_high=mean+radius,p=p)


def holm(rows):
    order=sorted(range(len(rows)),key=lambda i:rows[i]['p'])
    last=0.
    for rank,index in enumerate(order):
        last=max(last,min(1.,(len(rows)-rank)*rows[index]['p']))
        rows[index]['p_holm']=last


def environment_summaries(rows):
    grouped={}
    for row in rows:
        i=row['identity'];env=i['environment']
        key=(i['condition'],env['seed'],i['system'],i['rule'])
        grouped.setdefault(key,[]).append(row)
    result=[]
    for (condition,env,system,rule),items in sorted(grouped.items()):
        assert len(items)==2 and len({i['identity']['initialization'] for i in items})==2
        values=dict(condition=condition,environment=env,group=items[0]['identity']['environment']['group'],system=system,rule=rule)
        for key in items[0]['metrics']:
            vv=[r['metrics'][key] for r in items]
            values[key]=float(np.mean(vv)) if all(v is not None for v in vv) else None
        result.append(values)
    return result


def contrasts(summaries):
    lookup={(r['condition'],r['environment'],r['system'],r['rule']):r for r in summaries}
    envs=sorted({r['environment'] for r in summaries})
    comparisons=[]
    for system in e.SYSTEMS:
        for candidate,reference in [('replay','sgd'),('agem','sgd'),('agem','replay')]:
            comparisons.append((system,candidate,system,reference,'within_system'))
    for rule in e.RULES:
        for candidate,reference in [('original','matching'),('gated','matching'),('original','monolith'),('gated','monolith'),('matching','monolith')]:
            comparisons.append((candidate,rule,reference,rule,'within_update'))
    aggregate=[];effects=[];guards=[]
    for condition in PLAN['conditions']:
        for cs,cr,bs,br,kind in comparisons:
            name=f'{cs}+{cr} vs {bs}+{br}'
            relative=[];absolute=[];strata={};guard_pass=True
            for env in envs:
                c=lookup[condition,env,cs,cr];b=lookup[condition,env,bs,br]
                absolute.append(c['mse_primary']-b['mse_primary'])
                rel=absolute[-1]/b['mse_primary'];relative.append(rel)
                strata.setdefault(c['group'],[]).append(rel)
                effects.append(dict(condition=condition,comparison=name,environment=env,group=c['group'],
                                    relative_effect=rel,absolute_effect=absolute[-1],candidate_mse=c['mse_primary'],reference_mse=b['mse_primary']))
                for metric in PLAN['protected_metrics']:
                    allowed=max(.01,.10*b[metric]);difference=c[metric]-b[metric]
                    ok=difference<=allowed+1e-12;guard_pass &= ok
                    guards.append(dict(condition=condition,comparison=name,environment=env,metric=metric,
                                       difference=difference,allowed_degradation=allowed,passed=ok))
            estimate=interval(relative)
            aggregate.append(dict(condition=condition,comparison=name,kind=kind,candidate_system=cs,candidate_rule=cr,
                                  reference_system=bs,reference_rule=br,**estimate,
                                  absolute_mean=float(np.mean(absolute)),benefiting_environments=sum(v<0 for v in relative),
                                  all_strata_benefit=all(np.mean(v)<0 for v in strata.values()),retention_guard_passed=bool(guard_pass)))
    assert len(aggregate)==54
    holm(aggregate)
    for row in aggregate:
        row['strong_prediction_benefit']=bool(row['mean']<=-.10 and row['ci_high']<0 and row['p_holm']<.05 and
                  row['benefiting_environments']>=4 and row['all_strata_benefit'] and row['retention_guard_passed'])
    interactions=[]
    for condition in PLAN['conditions']:
        for system in ('original','gated'):
            for rule in ('replay','agem'):
                values=[]
                for env in envs:
                    v=lambda s,u:lookup[condition,env,s,u]['mse_primary']
                    values.append((v(system,rule)-v(system,'sgd'))-(v('matching',rule)-v('matching','sgd')))
                interactions.append(dict(condition=condition,system=system,rule=rule,**interval(values),effects=json.dumps(values)))
    holm(interactions)
    return aggregate,effects,guards,interactions


def figures(rows,summaries,comparisons,effects,interactions,recovery,traces):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    folder=HERE/'figures';folder.mkdir(exist_ok=True)
    arms=[(s,u) for s in e.SYSTEMS for u in e.RULES]
    labels=[f'{s}\n{u}' for s,u in arms]
    colors=plt.get_cmap('tab10')
    def output(fig,name):
        fig.tight_layout();fig.savefig(folder/f'{name}.pdf',bbox_inches='tight')
        fig.savefig(folder/f'{name}.png',dpi=180,bbox_inches='tight');plt.close(fig)
    def vals(condition,metric):
        return [np.mean([r[metric] for r in summaries if r['condition']==condition and (r['system'],r['rule'])==arm]) for arm in arms]
    fig,axes=plt.subplots(2,2,figsize=(15,9))
    for j,condition in enumerate(PLAN['conditions']):
        for k,(system,rule) in enumerate(arms):
            v=np.mean([traces[r['run_id']]['loss'] for r in rows if r['identity']['condition']==condition and
                      (r['identity']['system'],r['identity']['rule'])==(system,rule)],axis=0)
            axes[0,j].plot(np.arange(1,901),np.cumsum(v),label=f'{system}/{rule}',color=colors(k//3),linestyle=['-', '--', ':'][k%3])
        axes[0,j].set(title=f'{condition}: cumulative causal prediction error',xlabel='Observed update',ylabel='Cumulative MSE')
        axes[0,j].axvline(100,color='gray',lw=.6);axes[0,j].axvline(400,color='gray',lw=.6)
        axes[1,j].bar(np.arange(12),vals(condition,'mse_acquisition'),color=[colors(i//3) for i in range(12)])
        axes[1,j].set(title='B/C/D acquisition: rounds 100–399',ylabel='Mean pre-update MSE')
        axes[1,j].set_xticks(range(12),labels,rotation=60,ha='right')
    axes[0,0].legend(ncol=2,fontsize=7)
    output(fig,'01_prediction_and_acquisition')
    fig,axes=plt.subplots(3,2,figsize=(16,13))
    pairs=[('A_after_B','A_after_B_best','Original A after B'),('zero_shot_unchanged','zero_shot_unchanged_best','Unchanged-task zero-shot returns'),
           ('dormant_after_A','dormant_after_A_best','Dormant B/C/D after first return A')]
    for i,(served,best,title) in enumerate(pairs):
        for j,condition in enumerate(PLAN['conditions']):
            x=np.arange(12);axes[i,j].bar(x-.18,vals(condition,served),.36,label='Causally served')
            axes[i,j].bar(x+.18,vals(condition,best),.36,label='Best task-average expert (observer)')
            axes[i,j].set(title=f'{condition}: {title}',ylabel='Probe MSE');axes[i,j].set_xticks(x,labels,rotation=60,ha='right')
    axes[0,0].legend(fontsize=8);output(fig,'02_retention_and_capability')
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for j,condition in enumerate(PLAN['conditions']):
        for k,arm in enumerate(arms):
            curve=[]
            for updates in e.n.CHECKPOINTS:
                vv=[r['current_served'] for r in recovery if r['condition']==condition and (r['system'],r['rule'])==arm and r['block']==4 and r['updates']==updates]
                curve.append(np.mean(vv))
            axes[j].plot(e.n.CHECKPOINTS,curve,label='/'.join(arm),color=colors(k//3),linestyle=['-','--',':'][k%3])
        axes[j].set(title=f'{condition}: first return of A',xlabel='Committed return updates',ylabel='Current-target served probe MSE')
    axes[0].legend(ncol=2,fontsize=7);output(fig,'03_return_recovery')
    fig,axes=plt.subplots(2,2,figsize=(15,9))
    for ax,metric,title in zip(axes.flat,['conflict_rate','protection_activation_rate','mean_energy_retained','eligible_step_rate'],
                 ['Gradient conflict (SGD sampled; protected methods every eligible step)', 'Projection activation / post-prefix steps',
                  'Raw direction energy / current-gradient energy', 'Steps with historical protection obligations']):
        x=np.arange(12)
        for j,condition in enumerate(PLAN['conditions']):
            ax.bar(x+(j-.5)*.36,vals(condition,metric),.36,label=condition)
        ax.set_title(title,fontsize=9);ax.set_xticks(x,labels,rotation=60,ha='right')
    axes[0,0].legend();output(fig,'04_protection_diagnostics')
    fig,axes=plt.subplots(2,2,figsize=(15,9))
    for ax,metric in zip(axes.flat,['within_visit_switches','across_visit_switches','serving_switches','protection_map_changes']):
        for j,condition in enumerate(PLAN['conditions']):
            ax.bar(np.arange(12)+(j-.5)*.36,vals(condition,metric),.36,label=condition)
        ax.set(title=metric.replace('_',' '),ylabel='Count per trajectory');ax.set_xticks(range(12),labels,rotation=60,ha='right')
    axes[0,0].legend();output(fig,'05_assignment_and_serving_switches')
    fig,axes=plt.subplots(4,2,figsize=(13,13),sharey=True)
    for i,system in enumerate(e.SYSTEMS):
        for j,condition in enumerate(PLAN['conditions']):
            for offset,rule in [(-.1,'replay'),(.1,'agem')]:
                name=f'{system}+{rule} vs {system}+sgd'
                vv=sorted([r for r in effects if r['condition']==condition and r['comparison']==name],key=lambda r:r['environment'])
                axes[i,j].scatter(np.arange(6)+offset,[100*r['relative_effect'] for r in vv],label=rule)
                axes[i,j].set_xticks(range(6),[f"{r['environment']}\n{r['group']}" for r in vv],fontsize=7)
            axes[i,j].axhline(0,color='gray',lw=.7);axes[i,j].axhline(-10,color='green',lw=.7,ls=':')
            axes[i,j].set(title=f'{system}: {condition}',ylabel='Relative MSE effect (%)')
    axes[0,0].legend();output(fig,'06_paired_environment_effects')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for j,condition in enumerate(PLAN['conditions']):
        vv=[r for r in interactions if r['condition']==condition]
        axes[j].errorbar(range(4),[r['mean'] for r in vv],yerr=[[r['mean']-r['ci_low'] for r in vv],[r['ci_high']-r['mean'] for r in vv]],fmt='o',capsize=4)
        axes[j].set_xticks(range(4),[r['system']+'\n'+r['rule'] for r in vv]);axes[j].axhline(0,color='gray',lw=.7)
        axes[j].set(title=condition,ylabel='Protection change minus matching protection change (MSE)')
    output(fig,'07_factorial_interactions')
    fig,axes=plt.subplots(1,3,figsize=(18,5))
    for ax,metric,title in zip(axes,['history_gradient_examples','amortized_simulation_cpu_seconds','persistent_numeric_bytes'],
                             ['Additional training gradient examples','Measured simulation CPU (seconds)','Persistent numeric bytes']):
        values=[np.mean([r['resources'][metric] for r in rows if (r['identity']['system'],r['identity']['rule'])==arm]) for arm in arms]
        ax.bar(range(12),values,color=[colors(i//3) for i in range(12)]);ax.set_title(title);ax.set_xticks(range(12),labels,rotation=60,ha='right')
    output(fig,'08_resource_tradeoffs')


def main():
    rows=[json.loads(line) for line in (BASE/'reporting/runs.jsonl').read_text().splitlines()]
    assert len(rows)==288
    out=BASE/'analysis';out.mkdir(exist_ok=True)
    summaries=environment_summaries(rows)
    comparisons,effects,guards,interactions=contrasts(summaries)
    for name,data in [('environment_summaries',summaries),('comparisons',comparisons),('paired_effects',effects),
                      ('retention_guards',guards),('interactions',interactions)]:
        write_csv(out/f'{name}.csv',data)
    aggregates=[]
    for condition in PLAN['conditions']:
        for system in e.SYSTEMS:
            for rule in e.RULES:
                subset=[r for r in summaries if (r['condition'],r['system'],r['rule'])==(condition,system,rule)]
                aggregates.append(dict(condition=condition,system=system,rule=rule,
                     **{key:float(np.mean([r[key] for r in subset])) for key in subset[0] if key not in
                        ('condition','environment','group','system','rule') and all(r[key] is not None for r in subset)}))
    write_csv(out/'aggregate_metrics.csv',aggregates)
    recovery=[];traces={};diagnostic_rows=[]
    for row in rows:
        state,trace,events,_=load_checkpoint(BASE/'reporting/runs'/row['run_id']/'checkpoint.npz')
        traces[row['run_id']]={'loss':trace['loss']}
        identity=row['identity']
        common={k:identity[k] for k in ('condition','system','rule','initialization')}
        common['environment']=identity['environment']['seed']
        for ev in events:
            matrix=np.asarray(ev['matrix']);r=ev['regime'];ids=ev['identities']
            a_server=ids.index(ev['servers'][0])
            recovery.append(dict(common,block=ev['block'],updates=ev['updates'],task=r,
                    current_served=ev['served'][r],current_best=float(matrix[:,ev['targets'][r]].min()),
                    original_A_served=float(matrix[a_server,0]),original_A_best=float(matrix[:,0].min())))
        for phase in range(4):
            observed=(trace['phase']==phase)&trace['observer_valid'].astype(bool)
            paired=(trace['phase']==phase)&trace['gradient_pair_valid'].astype(bool)
            phase_mask=trace['phase']==phase
            if not phase_mask.any():continue
            diagnostic_rows.append(dict(common,phase=phase,steps=int(phase_mask.sum()),observations=int(observed.sum()),
                    gradient_pairs=int(paired.sum()),conflict_rate=float(trace['conflict'][paired].mean()) if paired.any() else None,
                    projected_steps=int(trace['projected'][phase_mask].sum()),
                    current_progress=float(trace['current_progress'][phase_mask].mean()),
                    sampled_current_loss_sacrifice=float((trace['current_loss_after'][observed]-trace['unrestricted_current_after'][observed]).mean()),
                    mean_current_gradient_norm=float(trace['grad_norm'][phase_mask].mean()),
                    mean_alignment=float(trace['alignment'][phase_mask].mean()),
                    mean_redundancy_gap=float(trace['redundancy_gap'][observed].mean())))
    write_csv(out/'recovery.csv',recovery);write_csv(out/'diagnostics_by_phase.csv',diagnostic_rows)
    write_csv(out/'resources.csv',[dict(run_id=r['run_id'],**{k:r['identity'][k] for k in ('system','rule','condition')},**r['resources']) for r in rows])
    figures(rows,summaries,comparisons,effects,interactions,recovery,traces)
    save(out/'summary.json',dict(environment_count=6,reporting_trajectories=288,
         primary_family_size=54,interaction_family_size=8,
         strong_benefits=[r for r in comparisons if r['strong_prediction_benefit']],
         aggregates=aggregates,comparisons=comparisons,interactions=interactions))
    print(json.dumps(dict(strong_benefits=[(r['condition'],r['comparison']) for r in comparisons if r['strong_prediction_benefit']],
                         outputs=str(out)),indent=2))


if __name__=='__main__':
    main()
