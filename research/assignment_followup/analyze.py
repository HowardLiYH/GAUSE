"""Predefined paired analysis and descriptive mechanism figures; no training."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/gause-assignment-matplotlib')
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .core import ARMS, sha, save, event_losses, neural
from .study import BASE, HERE, PLAN, read, lock_design

LABELS = {'selected_fixed':'Selected fixed', 'matching':'Matching', 'gause':'GAUSE continuous',
          'gause_frozen':'GAUSE frozen', 'matching_frozen':'Matching frozen'}
COLORS = dict(zip(ARMS, ['#0072B2','#D55E00','#009E73','#56B4E9','#CC79A7']))
GROUP_LABELS = {'0011':'AB | CD', '0101':'AC | BD', '0110':'AD | BC'}
COMPARISONS = [('gause','gause_frozen'), ('gause_frozen','gause'), ('matching','matching_frozen'),
               ('matching_frozen','matching'), ('gause_frozen','matching_frozen'),
               ('matching_frozen','gause_frozen'), ('gause','matching'),
               ('gause','selected_fixed'), ('gause_frozen','selected_fixed'),
               ('matching','selected_fixed'), ('matching_frozen','selected_fixed')]


def write_csv(path, rows):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def interval(values, level=.95):
    x = np.asarray(values, dtype=float)
    half = float(student_t.ppf((1+level)/2, len(x)-1) * x.std(ddof=1)/np.sqrt(len(x)))
    return float(x.mean()-half), float(x.mean()+half)


def stratified_interval(values, groups):
    x = np.asarray(values)
    indices = [np.flatnonzero(np.asarray(groups)==group) for group in sorted(set(groups))]
    assert all(len(index)==2 for index in indices)
    choices = [list(itertools.product(index, repeat=2)) for index in indices]
    means = [x[np.asarray(sample).ravel()].mean() for sample in itertools.product(*choices)]
    assert len(means) == 64
    return np.quantile(means, [.025,.975]).tolist()


def main():
    lock = lock_design(); out = BASE/'reporting'; figures = HERE/'figures'; figures.mkdir(exist_ok=True)
    environments = lock['selection']['environments']; seeds = [e['seed'] for e in environments]
    groups = [e['group'] for e in environments]
    records = [json.loads(line) for line in (out/'runs.jsonl').read_text().splitlines()]
    assert len(records)==120 and len({r['run_id'] for r in records})==120
    lookup={}; traces={}; events={}; run_rows=[]; event_rows=[]; assignment_rows=[]; gradient_rows=[]; discovery=[]; first_b=[]
    for record in records:
        identity=record['identity']; key=tuple(identity[k] for k in ('condition','environment_seed','initialization_seed','arm'))
        assert key not in lookup; lookup[key]=record
        folder=out/'runs'/record['run_id']
        for name, expected in record['file_hashes'].items(): assert sha(folder/name)==expected
        with np.load(folder/'trace.npz',allow_pickle=False) as z: trace={k:z[k].copy() for k in z.files}
        assert all(np.isfinite(v).all() for v in trace.values())
        np.testing.assert_array_equal(trace['loss'], trace['all_loss'][np.arange(900),trace['server_id']])
        assert trace['loss'][400:].mean()==record['metrics']['mse_post']
        np.testing.assert_allclose(np.exp(trace['loga']).sum(axis=2),1,atol=1e-13)
        ev=read(folder/'events.json'); assert len(ev)==54
        traces[key]=trace; events[key]=ev
        all_returns=[e for e in ev if e['block']>=4 and e['updates']==0]
        record['metrics']['zero_shot_all']=float(np.mean([e['served'][e['regime']] for e in all_returns]))
        record['metrics']['zero_shot_all_best']=float(np.mean([event_losses(e)[1][e['regime']] for e in all_returns]))
        common={k:identity[k] for k in ('condition','environment_seed','initialization_seed','group','arm')}
        common['run_id']=record['run_id']
        run_rows.append(dict(common,**record['metrics'],**record['resources']))
        if identity['arm']=='selected_fixed': mapping=np.array(identity['configuration']['fixed_map'])
        else: mapping=np.array(read(folder/'fork.json')['extracted_map'])
        family=np.array(record['family'])
        if identity['condition']=='unchanged' and identity['arm'] in ('gause','matching'):
            # Post-hoc local score explanation; no new training or success criterion.
            a_owner=int(trace['winner_id'][99]); q=1/(1+trace['all_loss'][100]/1.01)
            affinity=np.exp(trace['loga'][99]); scores=trace['scores'][100]
            last=next(e for e in ev if e['block']==0 and e['updates']==100)
            first_b.append(dict(common,A_owner=a_owner,B_recipient=int(trace['winner_id'][100]),
                                B_competence_best=int(np.argmin(trace['all_loss'][100])),
                                same_family_A_B=int(family[0]==family[1]),
                                quality0=q[0],quality1=q[1],score0=scores[0],score1=scores[1],
                                A_owner_affinity_A=affinity[a_owner,0],A_owner_affinity_B=affinity[a_owner,1],
                                A_owner_AB_gradient_cosine=last['gradient_cosines'][a_owner][0][1]))
        grouped=bool(np.array_equal(mapping,family) or np.array_equal(mapping,1-family))
        discovery.append(dict(common,extracted_map=''.join(map(str,mapping)),balanced=int((mapping==0).sum()==2),
                              family_grouped=int(grouped),learner0_tasks=int((mapping==0).sum()),
                              final_map=''.join(map(str,trace['assignment'][-1])),
                              final_family_grouped=int(np.array_equal(trace['assignment'][-1],family) or np.array_equal(trace['assignment'][-1],1-family))))
        for event in ev:
            served,best,gap=event_losses(event)
            row=dict(common,block=event['block'],updates=event['updates'],regime=event['regime'],
                     active_served=float(served[event['regime']]),active_best=float(best[event['regime']]),
                     macro_served=float(served.mean()),macro_best=float(best.mean()),macro_serving_gap=float(gap.mean()))
            for task in range(4):
                row[f'task{task}_served']=served[task]; row[f'task{task}_best']=best[task]; row[f'task{task}_gap']=gap[task]
            for learner in range(2):
                for target in range(5): row[f'learner{learner}_target{target}']=event['matrix'][learner][target]
            event_rows.append(row)
            if event['updates']==100:
                for learner in range(2):
                    for u,v in itertools.combinations(range(4),2):
                        gradient_rows.append(dict(common,block=event['block'],learner=learner,task_a=u,task_b=v,
                                                  same_family=int(family[u]==family[v]),cosine=event['gradient_cosines'][learner][u][v]))
        for block,task in enumerate(neural.SCHEDULE):
            for learner in range(2):
                assignment_rows.append(dict(common,block=block,task=task,learner=learner,
                                            updates=int((trace['winner_id'][100*block:100*(block+1)]==learner).sum())))
    metrics=list(records[0]['metrics']); means={}; aggregate=[]
    for condition,arm,metric in itertools.product(PLAN['conditions'],ARMS,metrics):
        vals=np.array([np.mean([lookup[condition,seed,init,arm]['metrics'][metric] for init in PLAN['initializations']]) for seed in seeds])
        means[condition,arm,metric]=vals; low,high=interval(vals)
        aggregate.append(dict(condition=condition,arm=arm,metric=metric,mean=float(vals.mean()),t95_low=low,t95_high=high,
                              **{f'env{seed}':float(value) for seed,value in zip(seeds,vals)},
                              **{f'group{group}':float(vals[np.array(groups)==group].mean()) for group in sorted(set(groups))}))
    paired=[]; pair_lookup={}
    for condition,(candidate,baseline),metric in itertools.product(PLAN['conditions'],COMPARISONS,metrics):
        x=means[condition,candidate,metric]; y=means[condition,baseline,metric]
        difference=x-y; low,high=interval(difference)
        row=dict(condition=condition,candidate=candidate,baseline=baseline,metric=metric,
                 candidate_mean=float(x.mean()),baseline_mean=float(y.mean()),difference=float(difference.mean()),
                 difference_t95_low=low,difference_t95_high=high,environments_improved=int((difference<0).sum()))
        # Ratios are not defined for zero/negative reference metrics (e.g. switches or net transfer).
        if np.all(y>0):
            relative=difference/y; lo,hi=interval(relative); lo90,hi90=interval(relative,.90)
            bootlo,boothi=stratified_interval(relative,groups)
            row.update(relative_harm=float(relative.mean()),relative_t95_low=lo,relative_t95_high=hi,
                       relative_t90_low=lo90,relative_t90_high=hi90,stratified95_low=bootlo,stratified95_high=boothi,
                       **{f'env{seed}_relative_harm':float(v) for seed,v in zip(seeds,relative)},
                       **{f'group{group}_relative_harm':float(relative[np.array(groups)==group].mean()) for group in sorted(set(groups))})
        else:
            row.update({k:'' for k in ['relative_harm','relative_t95_low','relative_t95_high','relative_t90_low','relative_t90_high',
                                      'stratified95_low','stratified95_high', *[f'env{s}_relative_harm' for s in seeds],
                                      *[f'group{g}_relative_harm' for g in sorted(set(groups))]]})
        paired.append(row); pair_lookup[condition,candidate,baseline,metric]=row
    decisions={}
    for candidate,baseline in COMPARISONS:
        cells=[]
        for condition in PLAN['conditions']:
            primary=pair_lookup[condition,candidate,baseline,'mse_post']; protection=[]
            for metric in PLAN['protected_metrics']:
                x=means[condition,candidate,metric];y=means[condition,baseline,metric]
                harmed=(x-y)>np.maximum(.01,.1*y)
                protection.append(dict(metric=metric,environments_harmed=[seed for seed,bad in zip(seeds,harmed) if bad],pass_gate=not bool(harmed.any())))
            protected=all(p['pass_gate'] for p in protection)
            benefit=(primary['relative_harm']<=-.10 and primary['relative_t95_high']<0 and primary['environments_improved']>=4
                     and all(primary[f'group{group}_relative_harm']<0 for group in set(groups)))
            cells.append(dict(condition=condition,relative_post_harm=primary['relative_harm'],
                              benefit_gate=bool(benefit),protection_gate=protected,
                              joint_benefit=bool(benefit and protected),
                              prediction_noninferiority=bool(primary['relative_t90_high']<.05),
                              prediction_equivalence=bool(primary['relative_t90_low']>-.05 and primary['relative_t90_high']<.05),
                              protected_noninferiority=bool(primary['relative_t90_high']<.05 and protected),protection=protection))
        decisions[candidate+'_vs_'+baseline]={'conditions':cells,'joint_benefit_both':all(c['joint_benefit'] for c in cells),
                                             'protected_noninferiority_both':all(c['protected_noninferiority'] for c in cells),
                                             'prediction_equivalence_both':all(c['prediction_equivalence'] for c in cells)}
    interaction=[]
    for condition in PLAN['conditions']:
        values=(means[condition,'gause','mse_post']-means[condition,'gause_frozen','mse_post']
                -means[condition,'matching','mse_post']+means[condition,'matching_frozen','mse_post'])
        lo,hi=interval(values)
        interaction.append(dict(condition=condition,mean=float(values.mean()),t95_low=lo,t95_high=hi,
                                **{f'env{s}':float(v) for s,v in zip(seeds,values)}))
    for name,rows in [('run_metrics',run_rows),('event_metrics',event_rows),('aggregate',aggregate),('paired_comparisons',paired),
                      ('discovery_maps',discovery),('block_assignments',assignment_rows),('gradient_alignment',gradient_rows),
                      ('first_B_posthoc_diagnostic',first_b),('interaction',interaction)]:
        write_csv(out/(name+'.csv'),rows)
    save(out/'decisions.json',decisions)
    save(out/'validation.json',{'runs':120,'events':len(event_rows),'source_hash':lock['source_hash'],
                                'all_raw_hashes_verified':True,'all_numeric_traces_finite':True,'served_losses_verified':True})
    table=['| Return | Arm | Total MSE | Post-branch MSE | Dormant served | Dormant best | Serving gap |',
           '|---|---|---:|---:|---:|---:|---:|']
    for condition,arm in itertools.product(PLAN['conditions'],ARMS):
        vals=[means[condition,arm,m].mean() for m in ('mse_total','mse_post','dormant_after_A','dormant_after_A_best','dormant_after_A_serving_gap')]
        table.append('| '+condition+' | '+LABELS[arm]+' | '+' | '.join(f'{v:.5f}' for v in vals)+' |')
    (out/'summary.md').write_text('\n'.join(table)+'\n'); print('\n'.join(table))
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})
    def export(fig,name):
        fig.savefig(figures/(name+'.png'),bbox_inches='tight');fig.savefig(figures/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    def legend(fig,ax):
        handles,labels=ax.get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.02))
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax,condition in zip(axes,PLAN['conditions']):
        for arm in ARMS:
            losses=np.mean([traces[condition,s,i,arm]['loss'][400:] for s in seeds for i in PLAN['initializations']],axis=0)
            ax.plot(np.arange(1,501),losses.cumsum(),label=LABELS[arm],color=COLORS[arm])
        ax.set_title('A returns '+condition);ax.set_xlabel('Updates after branching');ax.set_ylabel('Cumulative pre-update MSE')
    legend(fig,axes[0]);fig.suptitle('Discovery versus adaptation · 6 environments × 2 initializations per arm')
    fig.tight_layout(rect=(0,.10,1,.95));export(fig,'prediction')
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharey=True)
    for row,(candidate,baseline) in enumerate([('gause','gause_frozen'),('gause_frozen','matching_frozen')]):
        for col,condition in enumerate(PLAN['conditions']):
            ax=axes[row,col];pair=pair_lookup[condition,candidate,baseline,'mse_post']
            for j,(seed,group) in enumerate(zip(seeds,groups)):
                ax.scatter(j,100*pair[f'env{seed}_relative_harm'],color={'0011':'#0072B2','0101':'#D55E00','0110':'#009E73'}[group],s=45)
            mean=100*pair['relative_harm'];ax.errorbar(6.2,mean,yerr=[[mean-100*pair['relative_t95_low']],[100*pair['relative_t95_high']-mean]],fmt='kD',capsize=4)
            ax.axhline(0,color='.5',lw=.8);ax.axhline(-10,color='.8',ls='--')
            ax.set_xticks(list(range(6))+[6.2],[str(s) for s in seeds]+['Mean\n95% t'],rotation=30,ha='right')
            ax.set_title(f'{LABELS[candidate]} minus {LABELS[baseline]} · {condition}');ax.set_ylabel('Relative post-branch harm (%)')
    for group,color in [('0011','#0072B2'),('0101','#D55E00'),('0110','#009E73')]:
        axes[0,0].scatter([],[],color=color,label=GROUP_LABELS[group])
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.01),title='Task grouping; dashed line = −10% benefit margin')
    fig.suptitle('Paired environment effects · below zero favors the first method')
    fig.tight_layout(rect=(0,.08,1,.95));export(fig,'paired_effects')
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),sharey=True)
    for ax,condition in zip(axes,PLAN['conditions']):
        best=[means[condition,a,'dormant_after_A_best'].mean() for a in ARMS]
        gap=[means[condition,a,'dormant_after_A_serving_gap'].mean() for a in ARMS]
        ax.bar(range(5),best,label='Best available learner (offline)',color='#009E73')
        ax.bar(range(5),gap,bottom=best,label='Additional causal serving loss',color='#E69F00')
        ax.set_xticks(range(5),[LABELS[a] for a in ARMS],rotation=25,ha='right')
        ax.set_title('A returns '+condition);ax.set_ylabel('Dormant B/C/D MSE after first A return')
    legend(fig,axes[0]);fig.tight_layout(rect=(0,.08,1,1));export(fig,'retention_decomposition')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax,condition in zip(axes,PLAN['conditions']):
        for arm in ARMS:
            vals=[np.mean([next(e['served'][0] for e in events[condition,s,i,arm] if e['block']==4 and e['updates']==k)
                           for s in seeds for i in PLAN['initializations']]) for k in neural.CHECKPOINTS]
            ax.plot(range(6),vals,'o-',ms=3,color=COLORS[arm],label=LABELS[arm])
        ax.set_xticks(range(6),neural.CHECKPOINTS);ax.set_xlabel('Updates on first returning A');ax.set_ylabel('Served A probe MSE');ax.set_title(condition.capitalize())
    legend(fig,axes[0]);fig.tight_layout(rect=(0,.12,1,1));export(fig,'recovery')
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for row,metric in enumerate(('post_damage','post_transfer')):
        for col,condition in enumerate(PLAN['conditions']):
            ax=axes[row,col];vals=[means[condition,a,metric].mean() for a in ARMS]
            ax.bar(range(5),vals,color=[COLORS[a] for a in ARMS]);ax.set_xticks(range(5),[LABELS[a] for a in ARMS],rotation=25,ha='right')
            ax.set_ylabel('Sum of local dormant loss '+('increases' if row==0 else 'decreases'));ax.set_title(condition.capitalize())
    fig.suptitle('Post-branch interference and transfer · previously seen inactive tasks only')
    fig.tight_layout(rect=(0,0,1,.95));export(fig,'interference')
    fig,axes=plt.subplots(5,1,figsize=(12,8),sharex=True)
    for ax,arm in zip(axes,ARMS):
        data=traces['changed',seeds[0],PLAN['initializations'][0],arm]['assignment'].T
        ax.imshow(data,aspect='auto',interpolation='nearest',vmin=-1,vmax=1,cmap=matplotlib.colors.ListedColormap(['#eeeeee','#0072B2','#D55E00']))
        ax.axvline(399.5,color='black',ls='--',lw=1);ax.set_yticks(range(4),list('ABCD'));ax.set_ylabel(LABELS[arm])
    axes[-1].set_xlabel('Round');fig.suptitle(f'Actual last training recipient · env {seeds[0]}, init {PLAN["initializations"][0]}, changed A\nBlue: learner 0; orange: learner 1; grey: not yet trained; all runs in block-assignment CSV')
    fig.tight_layout(rect=(0,0,1,.94));export(fig,'assignments')
    fig,ax=plt.subplots(figsize=(10,4))
    matrix=np.array([[np.mean([r['family_grouped'] for r in discovery if r['condition']=='unchanged' and r['environment_seed']==s and r['arm']==a]) for a in ARMS] for s in seeds])
    ax.imshow(matrix,vmin=0,vmax=1,cmap='Blues',aspect='auto')
    ax.set_xticks(range(5),[LABELS[a] for a in ARMS]);ax.set_yticks(range(6),[f'{s}: {GROUP_LABELS[g]}' for s,g in zip(seeds,groups)])
    for i,j in itertools.product(range(6),range(5)):ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',color='white' if matrix[i,j]>.5 else 'black')
    ax.set_title('Extracted discovery map matches hidden family grouping · fraction of two initializations')
    fig.tight_layout();export(fig,'discovery_grouping')
    print(json.dumps({k:{a:v[a] for a in ('joint_benefit_both','protected_noninferiority_both','prediction_equivalence_both')} for k,v in decisions.items()},indent=2))


if __name__=='__main__':
    main()
