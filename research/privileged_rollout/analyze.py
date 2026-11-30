"""Read-only paired analysis and estimation diagnostics. Never trains."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/gause-assignment-matplotlib')
import itertools
import json
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.assignment_followup.analyze import interval,stratified_interval,write_csv
from research.assignment_followup.core import event_losses
from research.quality_gate.analyze import mapping as old_mapping
from .core import c,n
ARMS=(*c.ARMS,"privileged");PHASES=c.PHASES;COSTS=c.COSTS;sha=c.sha;save=c.save
from .study import BASE,HERE,PLAN,read,lock_design,baseline_rows,old
LABELS=dict(matching='Matching',memory_matching='Memory matching',gain='Gain preview',utility='Practical G − D',privileged='Privileged G − D')
COLORS=dict(zip(ARMS,['#0072B2','#E69F00','#CC79A7','#009E73','#D55E00']))
GROUPS={'0011':'AB | CD','0101':'AC | BD','0110':'AD | BC'}
COMPARISONS=[('privileged',a) for a in c.ARMS]

def write_csv(path,rows):
    import csv
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');writer.writeheader();writer.writerows(rows)


def estimation(rows):
    e=np.array([r['estimated_damage'] for r in rows]);d=np.array([r['reference_damage'] for r in rows]);g=np.array([r['estimated_gain']-r['reference_gain'] for r in rows])
    p=e>1e-8;q=d>1e-8;tp=int((p&q).sum());tn=int((~p&~q).sum());fp=int((p&~q).sum());fn=int((~p&q).sum())
    corr=len(e)>1 and e.std()>1e-12 and d.std()>1e-12
    return dict(candidates=len(rows),damage_pearson=float(np.corrcoef(e,d)[0,1]) if corr else '',
        damage_spearman=float(spearmanr(e,d).statistic) if corr else '',damage_mae=float(np.abs(e-d).mean()),
        gain_mae=float(np.abs(g).mean()),gain_rmse=float(np.sqrt(np.mean(g*g))),gain_bias=float(g.mean()),
        harmful_accuracy=float((p==q).mean()),harmful_precision=tp/(tp+fp) if tp+fp else '',harmful_recall=tp/(tp+fn) if tp+fn else '',
        harmful_specificity=tn/(tn+fp) if tn+fp else '',harmful_balanced_accuracy=.5*(tp/(tp+fn)+tn/(tn+fp)) if (tp+fn)*(tn+fp) else '',
        true_positive=tp,true_negative=tn,false_positive=fp,false_negative=fn,reference_harmful_rate=float(q.mean()),estimated_harmful_rate=float(p.mean()))

def choices_summary(rows):
    changed=[r for r in rows if r['damage_changes_gain']]
    return dict(rounds=len(rows),damage_changes_gain_rate=float(np.mean([r['damage_changes_gain'] for r in rows])),
        all_negative_rate=float(np.mean([r['all_negative'] for r in rows])),exact_utility_tie_rate=float(np.mean([r['exact_utility_tie'] for r in rows])),
        near_utility_tie_rate=float(np.mean([r['near_utility_tie'] for r in rows])),
        selected_less_damaging_rate=float(np.mean([r['chosen_reference_damage']<r['rejected_reference_damage']-1e-8 for r in rows])),
        selected_more_damaging_rate=float(np.mean([r['chosen_reference_damage']>r['rejected_reference_damage']+1e-8 for r in rows])),
        selected_minus_rejected_damage=float(np.mean([r['chosen_reference_damage']-r['rejected_reference_damage'] for r in rows])),
        privileged_utility_regret=float(np.mean([r['reference_utility_regret'] for r in rows])),
        privileged_choice_agreement=float(np.mean([r['privileged_choice_agreement'] for r in rows])),
        omitted_positive_transfer=float(np.mean([r['chosen_reference_positive_transfer'] for r in rows])),
        zero_population_gain_despite_individual_rate=float(np.mean([r['zero_population_gain_despite_individual'] for r in rows])),
        utility_differs_matching=float(np.mean([r['utility_differs_matching'] for r in rows])),
        utility_differs_memory_matching=float(np.mean([r['utility_differs_memory_matching'] for r in rows])),
        overrides=len(changed),override_reference_damage_change=float(np.mean([r['utility_minus_gain_reference_damage'] for r in changed])) if changed else '',
        override_reference_utility_change=float(np.mean([r['utility_minus_gain_reference_utility'] for r in changed])) if changed else '',
        override_damage_better_rate=float(np.mean([r['utility_minus_gain_reference_damage'] < -1e-8 for r in changed])) if changed else '',
        override_damage_worse_rate=float(np.mean([r['utility_minus_gain_reference_damage'] > 1e-8 for r in changed])) if changed else '')

def main():
    lock=lock_design();out=BASE/'reporting';envs=[dict(seed=seed,group=old.family_metadata(seed)[1]) for seed in PLAN['environments']];seeds=[e['seed'] for e in envs];groups=np.array([e['group'] for e in envs])
    records=baseline_rows()+[json.loads(s) for s in (out/'runs.jsonl').read_text().splitlines()];assert len(records)==120
    lookup={};traces={};events={};runs=[];evrows=[];blocks=[];assignments=[];discovery=[];phases=[];candidates=[];choices=[];gradients=[]
    for rec in records:
        ident=rec['identity'];key=tuple(ident[k] for k in ('condition','environment_seed','initialization_seed','arm'));assert key not in lookup;lookup[key]=rec
        folder=(out if ident['arm']=='privileged' else old.BASE/'reporting')/'runs'/rec['run_id']
        for name,h in rec['file_hashes'].items():assert sha(folder/name)==h
        with np.load(folder/'trace.npz',allow_pickle=False) as z:tr={k:z[k].copy() for k in z.files}
        assert all(np.isfinite(v).all() for v in tr.values());np.testing.assert_array_equal(tr['loss'],tr['all_loss'][np.arange(900),tr['server_id']])
        assert tr['loss'][100:].mean()==rec['metrics']['mse_primary'];traces[key]=tr;ev=read(folder/'events.json');events[key]=ev
        common={k:ident[k] for k in ('condition','environment_seed','initialization_seed','group','arm')};common['run_id']=rec['run_id'];arm=ident['arm']
        runs.append(dict(common,**rec['metrics'],**rec['resources']));family=np.array(rec['family'])
        mapping=lambda stop:old_mapping(tr,'matching' if arm in ('matching','memory_matching') else arm,stop)
        dm=mapping(400);fm=mapping(900);grouped=lambda m:bool(np.array_equal(m,family) or np.array_equal(m,1-family))
        discovery.append(dict(common,discovery_map=''.join(map(str,dm)),family_grouped=int(grouped(dm)),balanced=int((dm==0).sum()==2),final_map=''.join(map(str,fm)),final_family_grouped=int(grouped(fm))))
        for e in ev:
            served,best,gap=event_losses(e);row=dict(common,block=e['block'],updates=e['updates'],regime=e['regime'],phase=PHASES[int(tr['phase'][100*e['block']])],active_served=served[e['regime']],active_best=best[e['regime']],macro_served=float(served.mean()),macro_best=float(best.mean()),macro_serving_gap=float(gap.mean()))
            for s in range(4):
                for name,value in [('served',served),('best',best),('gap',gap)]:row[f'task{s}_{name}']=value[s]
            for j,s in itertools.product(range(2),range(5)):row[f'learner{j}_target{s}']=e['matrix'][j][s]
            evrows.append(row)
            if e['updates']==100:
                for j in range(2):
                    for a,b in itertools.combinations(range(4),2):gradients.append(dict(common,block=e['block'],learner=j,task_a=a,task_b=b,same_family=int(family[a]==family[b]),cosine=e['gradient_cosines'][j][a][b]))
        for b,r in enumerate(n.SCHEDULE):
            before=next(e for e in ev if e['block']==b and e['updates']==0);after=next(e for e in ev if e['block']==b and e['updates']==100)
            sb,bb,_=event_losses(before);sa,ba,_=event_losses(after)
            blocks.append(dict(common,block=b,task=r,phase=PHASES[int(tr['phase'][100*b])],mse=float(tr['loss'][100*b:100*(b+1)].mean()),current_probe_before=sb[r],current_probe_after=sa[r],active_best_before=bb[r],active_best_after=ba[r],original_A_before=before['matrix'][before['servers'][0]][0],original_A_after=after['matrix'][after['servers'][0]][0]))
            for j in range(2):assignments.append(dict(common,block=b,task=r,learner=j,updates=int((tr['winner_id'][100*b:100*(b+1)]==j).sum())))
        for p in (1,2,3):
            ix=np.flatnonzero(tr['phase']==p)
            if not len(ix):continue
            served_delta=[];refdamage=[];reftransfer=[]
            for t in ix:
                active=n.SCHEDULE[t//100];seen=set(n.SCHEDULE[:t//100+1])-{active};served_delta.extend(tr['dormant_delta'][t,sorted(seen)])
                j=tr['winner_id'][t];refdamage.append(tr['reference_damage'][t,j]);reftransfer.append(tr['reference_transfer'][t,j])
            d=np.array(served_delta)
            phases.append(dict(common,phase=PHASES[p],rounds=len(ix),mse=float(tr['loss'][ix].mean()),cumulative_error=float(tr['loss'][ix].sum()),recipient_switches=int(tr['recipient_switch'][ix].sum()),map_switches=int(tr['map_switches'][ix].sum()),served_local_damage=float(np.maximum(d,0).sum()),served_local_transfer=float(np.maximum(-d,0).sum()),population_damage_mean=float(np.mean(refdamage)),population_transfer_mean=float(np.mean(reftransfer)),native_cpu_seconds=float(tr['native_cpu'][ix].sum()),observer_cpu_seconds=float(tr['observer_cpu'][ix].sum())))
        if arm not in ('gain','utility','privileged'):continue
        for t in range(100,900):
            p=PHASES[int(tr['phase'][t])];base=dict(common,round=t,phase=p,task=int(n.SCHEDULE[t//100]));w=int(tr['winner_id'][t]);g=int(tr['gain_id'][t]);u=int(tr['utility_id'][t]);r=base['task']
            for j in range(2):
                candidates.append(dict(base,learner=j,selected=int(j==w),estimated_gain=tr['estimated_gain'][t,j],estimated_damage=tr['estimated_damage'][t,j],estimated_utility=tr['estimated_utility'][t,j],reference_gain=tr['reference_gain'][t,j],reference_damage=tr['reference_damage'][t,j],reference_utility=tr['reference_utility'][t,j],reference_positive_transfer=tr['reference_transfer'][t,j],individual_gain=tr['individual_gain'][t,j],current_best_learner=int(tr['assessment_before'][t,:,r].argmin())))
            choices.append(dict(base,chosen=w,gain_winner=g,utility_winner=u,damage_changes_gain=int(g!=u),all_negative=int(tr['all_negative'][t]),exact_utility_tie=int(tr['exact_utility_tie'][t]),near_utility_tie=int(tr['near_utility_tie'][t]),chosen_reference_damage=tr['reference_damage'][t,w],rejected_reference_damage=tr['reference_damage'][t,1-w],chosen_reference_positive_transfer=tr['reference_transfer'][t,w],reference_utility_regret=float(tr['reference_utility'][t].max()-tr['reference_utility'][t,w]),privileged_choice_agreement=int(w==tr['reference_utility_id'][t]),utility_minus_gain_reference_damage=float(tr['reference_damage'][t,u]-tr['reference_damage'][t,g]),utility_minus_gain_reference_utility=float(tr['reference_utility'][t,u]-tr['reference_utility'][t,g]),zero_population_gain_despite_individual=float(((tr['estimated_gain'][t]==0)&(tr['individual_gain'][t]>1e-8)).mean()),utility_differs_matching=int(u!=tr['counterfactual_matching_id'][t]),utility_differs_memory_matching=int(u!=tr['counterfactual_memory_matching_id'][t])))
    means={};aggregate=[];paired=[];pairs={}
    for c,a,m in itertools.product(PLAN['conditions'],ARMS,list(records[0]['metrics'])):
        v=np.array([np.mean([lookup[c,s,i,a]['metrics'][m] for i in PLAN['initializations']]) for s in seeds]);means[c,a,m]=v;lo,hi=interval(v)
        aggregate.append(dict(condition=c,arm=a,metric=m,mean=float(v.mean()),t95_low=lo,t95_high=hi,**{f'env{s}':float(x) for s,x in zip(seeds,v)},**{f'group{g}':float(v[groups==g].mean()) for g in GROUPS}))
    relkeys=['relative_harm','relative_t95_low','relative_t95_high','relative_t90_low','relative_t90_high','stratified95_low','stratified95_high',*[f'env{s}_relative_harm' for s in seeds],*[f'group{g}_relative_harm' for g in GROUPS]]
    for c,(a,b),m in itertools.product(PLAN['conditions'],COMPARISONS,list(records[0]['metrics'])):
        x=means[c,a,m];y=means[c,b,m];d=x-y;lo,hi=interval(d)
        row=dict(condition=c,candidate=a,baseline=b,metric=m,candidate_mean=float(x.mean()),baseline_mean=float(y.mean()),difference=float(d.mean()),difference_t95_low=lo,difference_t95_high=hi,environments_improved=int((d<0).sum()),**{k:'' for k in relkeys})
        if (y>0).all():
            r=d/y;lo,hi=interval(r);l90,h90=interval(r,.90);sl,sh=stratified_interval(r,groups)
            row.update(relative_harm=float(r.mean()),relative_t95_low=lo,relative_t95_high=hi,relative_t90_low=l90,relative_t90_high=h90,stratified95_low=float(sl),stratified95_high=float(sh),**{f'env{s}_relative_harm':float(v) for s,v in zip(seeds,r)},**{f'group{g}_relative_harm':float(r[groups==g].mean()) for g in GROUPS})
        paired.append(row);pairs[c,a,b,m]=row
    decisions={}
    for a,b in COMPARISONS:
        cells=[]
        for c in PLAN['conditions']:
            primary=pairs[c,a,b,'mse_primary'];protection=[]
            for m in PLAN['protected_metrics']:
                x=means[c,a,m];y=means[c,b,m];harmed=x-y>np.maximum(.01,.1*y)
                protection.append(dict(metric=m,environments_harmed=[s for s,h in zip(seeds,harmed) if h],pass_gate=not bool(harmed.any())))
            protected=all(p['pass_gate'] for p in protection);benefit=primary['relative_harm']<=-.10 and primary['relative_t95_high']<0 and primary['environments_improved']>=4 and all(primary[f'group{g}_relative_harm']<0 for g in GROUPS)
            cells.append(dict(condition=c,relative_primary_harm=primary['relative_harm'],benefit_gate=bool(benefit),protection_gate=protected,joint_benefit=bool(benefit and protected),prediction_noninferiority=bool(primary['relative_t90_high']<.05),prediction_equivalence=bool(primary['relative_t90_low']>-.05 and primary['relative_t90_high']<.05),protected_noninferiority=bool(primary['relative_t90_high']<.05 and protected),protection=protection))
        decisions[a+'_vs_'+b]=dict(conditions=cells,joint_benefit_both=all(c['joint_benefit'] for c in cells),protected_noninferiority_both=all(c['protected_noninferiority'] for c in cells),prediction_equivalence_both=all(c['prediction_equivalence'] for c in cells))
    estenv=[];choiceenv=[];estaggregate=[];choiceaggregate=[];phaseaggregate=[]
    for c,a,p in itertools.product(PLAN['conditions'],('gain','utility','privileged'),('new_task','unchanged_return','changed_return')):
        cand=[r for r in candidates if (r['condition'],r['arm'],r['phase'])==(c,a,p)];ch=[r for r in choices if (r['condition'],r['arm'],r['phase'])==(c,a,p)]
        if not cand:continue
        envmetrics=[];envchoices=[]
        for s in seeds:
            x=dict(condition=c,arm=a,phase=p,environment_seed=s,**estimation([r for r in cand if r['environment_seed']==s]));estenv.append(x);envmetrics.append(x)
            y=dict(condition=c,arm=a,phase=p,environment_seed=s,**choices_summary([r for r in ch if r['environment_seed']==s]));choiceenv.append(y);envchoices.append(y)
        def mean_valid(rows,key):
            vals=[r[key] for r in rows if r[key]!=''];return float(np.mean(vals)) if vals else ''
        estaggregate.append(dict(condition=c,arm=a,phase=p,**{k:mean_valid(envmetrics,k) for k in envmetrics[0] if k not in ('condition','arm','phase','environment_seed')}))
        choiceaggregate.append(dict(condition=c,arm=a,phase=p,**{k:mean_valid(envchoices,k) for k in envchoices[0] if k not in ('condition','arm','phase','environment_seed')}))
    for c,a,p in itertools.product(PLAN['conditions'],ARMS,('new_task','unchanged_return','changed_return')):
        rows=[r for r in phases if (r['condition'],r['arm'],r['phase'])==(c,a,p)]
        if rows:phaseaggregate.append(dict(condition=c,arm=a,phase=p,**{k:float(np.mean([r[k] for r in rows])) for k in list(phases[0])[7:]}))
    tables=dict(run_metrics=runs,event_metrics=evrows,block_metrics=blocks,block_assignments=assignments,discovery_maps=discovery,gradient_alignment=gradients,phase_metrics=phases,phase_aggregate=phaseaggregate,candidate_diagnostics=candidates,choice_diagnostics=choices,estimation_by_environment=estenv,estimation_aggregate=estaggregate,choices_by_environment=choiceenv,choices_aggregate=choiceaggregate,aggregate=aggregate,paired_comparisons=paired)
    for name,rows in tables.items():write_csv(out/(name+'.csv'),rows)
    save(out/'decisions.json',decisions);save(out/'analysis_validation.json',dict(runs=len(records),events=len(evrows),candidate_rows=len(candidates),choice_rows=len(choices),raw_hashes_verified=True,source_hash=lock['source_hash']))
    table=['| Return | Arm | Primary MSE | Acquisition MSE | Return MSE | Dormant served | Dormant best |','|---|---|---:|---:|---:|---:|---:|']
    for c,a in itertools.product(PLAN['conditions'],ARMS):table.append('| '+c+' | '+LABELS[a]+' | '+' | '.join(f'{means[c,a,m].mean():.5f}' for m in ('mse_primary','mse_acquisition','mse_post','dormant_after_A','dormant_after_A_best'))+' |')
    (out/'summary.md').write_text('\n'.join(table)+'\n');print('\n'.join(table));plot(seeds,traces,events,means,pairs,estaggregate,choiceaggregate,runs,candidates)

def plot(seeds,traces,events,means,pairs,estim,choices,runs,candidates):
    figures=HERE/'figures';figures.mkdir(exist_ok=True);plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})
    def export(fig,name):fig.savefig(figures/(name+'.png'),bbox_inches='tight');fig.savefig(figures/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    def legend(fig,ax):
        h,l=ax.get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=5,bbox_to_anchor=(.5,0))
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax,c in zip(axes,PLAN['conditions']):
        for a in ARMS:
            v=np.mean([traces[c,s,i,a]['loss'][100:] for s in seeds for i in PLAN['initializations']],axis=0);ax.plot(np.arange(1,801),v.cumsum(),label=LABELS[a],color=COLORS[a])
        ax.axvline(300,color='.6',ls='--');ax.set(title='A returns '+c,xlabel='Rounds after common A training',ylabel='Cumulative pre-update error')
    legend(fig,axes[0]);fig.tight_layout(rect=(0,.08,1,1));export(fig,'prediction')
    fig,axes=plt.subplots(4,2,figsize=(12,13))
    for j,b in enumerate(('matching','memory_matching','gain','utility')):
        for k,c in enumerate(PLAN['conditions']):
            ax=axes[j,k];r=pairs[c,'privileged',b,'mse_primary'];v=100*np.array([r[f'env{s}_relative_harm'] for s in seeds]);ax.scatter(range(6),v,color=COLORS['privileged']);m=100*r['relative_harm'];ax.errorbar(6.2,m,yerr=[[m-100*r['relative_t95_low']],[100*r['relative_t95_high']-m]],fmt='kD',capsize=4)
            ax.axhline(0,color='.5');ax.axhline(-10,color='.6',ls='--');ax.set_xticks(list(range(6))+[6.2],[str(s) for s in seeds]+['Mean\n95% t'],rotation=30,ha='right');ax.set(title='Privileged G − D vs '+LABELS[b]+' · '+c,ylabel='Primary MSE harm (%)')
    fig.suptitle('Six paired environment effects · negative favors privileged G − D');fig.tight_layout(rect=(0,0,1,.97));export(fig,'paired_effects')
    fig,axes=plt.subplots(1,3,figsize=(14,4.8))
    for ax,(c,m,title) in zip(axes,[('unchanged','A_after_B','A retained after B'),('unchanged','dormant_after_A','B/C/D after unchanged A'),('changed','dormant_after_A','B/C/D after changed A')]):
        best=np.array([means[c,a,m+'_best'].mean() for a in ARMS]);served=np.array([means[c,a,m].mean() for a in ARMS]);ax.bar(range(len(ARMS)),best,label='Best available capability',color='#009E73');ax.bar(range(len(ARMS)),served-best,bottom=best,label='Additional serving loss',color='#E69F00');ax.set_xticks(range(len(ARMS)),[LABELS[a] for a in ARMS],rotation=25,ha='right');ax.set(title=title,ylabel='Frozen evaluation MSE')
    legend(fig,axes[0]);fig.tight_layout(rect=(0,.08,1,1));export(fig,'retention_decomposition')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax,c in zip(axes,PLAN['conditions']):
        for a in ARMS:
            v=[np.mean([next(e['served'][0] for e in events[c,s,i,a] if e['block']==4 and e['updates']==k) for s in seeds for i in PLAN['initializations']]) for k in n.CHECKPOINTS];ax.plot(range(6),v,'o-',color=COLORS[a],label=LABELS[a])
        ax.set_xticks(range(6),n.CHECKPOINTS);ax.set(title=c.capitalize()+' A',xlabel='Updates on first returning A',ylabel='Served A evaluation MSE')
    legend(fig,axes[0]);fig.tight_layout(rect=(0,.10,1,1));export(fig,'recovery')
    use=[r for r in estim if r['arm']=='privileged'];names=[r['condition']+'\n'+r['phase'].replace('_',' ') for r in use]
    fig,axes=plt.subplots(1,3,figsize=(15,4.8))
    for ax,keys,title in zip(axes,[('damage_pearson','damage_spearman'),('gain_mae','damage_mae'),('harmful_precision','harmful_recall','harmful_balanced_accuracy')],['Damage agreement','Absolute estimation error','Harmful-update identification']):
        width=.8/len(keys)
        for j,m in enumerate(keys):ax.bar(np.arange(len(use))+(j-(len(keys)-1)/2)*width,[r[m] for r in use],width=width,label=m.replace('_',' '))
        ax.set_xticks(range(len(use)),names,rotation=25,ha='right');ax.set_title(title);ax.set_ylim(0,ax.get_ylim()[1]*1.28);ax.legend(fontsize=7,loc='upper left')
    fig.suptitle('Privileged trajectory · equal-environment descriptive averages');fig.tight_layout(rect=(0,0,1,.94));export(fig,'estimation_accuracy')
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    for ax,c in zip(axes,PLAN['conditions']):
        use=[r for r in candidates if r['arm']=='privileged' and r['condition']==c][::37];x=np.array([r['estimated_damage'] for r in use]);y=np.array([r['reference_damage'] for r in use]);ax.scatter(x,y,s=7,alpha=.35,color=COLORS['privileged']);lim=max(x.max(),y.max());ax.plot([0,lim],[0,lim],color='.5',ls='--');ax.set(title=c.capitalize()+' A',xlabel='Fresh-assessment damage',ylabel='Independent diagnostic damage')
    fig.suptitle('Descriptive deterministic 1-in-37 display sample; all candidates retained in CSV');fig.tight_layout(rect=(0,0,1,.93));export(fig,'damage_scatter')
    use=[r for r in choices if r['arm']=='privileged'];names=[r['condition']+'\n'+r['phase'].replace('_',' ') for r in use]
    fig,axes=plt.subplots(1,3,figsize=(15,5))
    for j,m in enumerate(('damage_changes_gain_rate','all_negative_rate')):axes[0].bar(np.arange(len(use))+(j-.5)*.35,[100*r[m] for r in use],width=.35,label=m.replace('_',' '))
    axes[0].set(ylabel='Rounds (%)',title='How often damage affects choice');axes[0].set_ylim(0,85);axes[0].legend(fontsize=7,loc='upper left')
    for j,m in enumerate(('override_damage_better_rate','override_damage_worse_rate')):axes[1].bar(np.arange(len(use))+(j-.5)*.35,[100*r[m] for r in use],width=.35,label=m.replace('_',' '))
    axes[1].set(ylabel='Changed choices (%)',title='Independent damage on overrides');axes[1].set_ylim(0,130);axes[1].legend(fontsize=7,loc='upper left')
    axes[2].bar(range(len(use)),[r['privileged_utility_regret'] for r in use],color=COLORS['privileged']);axes[2].set(title='Gap to independent-probe choice',ylabel='Mean independent utility regret')
    for ax in axes:ax.set_xticks(range(len(use)),names,rotation=25,ha='right')
    fig.suptitle('Local diagnostics do not establish long-run causal retention effects');fig.tight_layout(rect=(0,0,1,.94));export(fig,'allocation_diagnostics')
    fig,axes=plt.subplots(1,3,figsize=(14,4.7))
    for ax,m,title in zip(axes,['native_cpu_seconds','native_gradients','native_forward_examples'],['Native step CPU (sampling separate)','Native gradient evaluations','Native learner-example forwards']):
        ax.bar(range(len(ARMS)),[np.mean([r[m] for r in runs if r['arm']==a]) for a in ARMS],color=[COLORS[a] for a in ARMS]);ax.set_xticks(range(len(ARMS)),[LABELS[a] for a in ARMS],rotation=25,ha='right');ax.set_title(title)
    fig.suptitle('All arms commit 900 updates; observer computation is accounted separately');fig.tight_layout(rect=(0,0,1,.93));export(fig,'resources')

if __name__=='__main__':main()
