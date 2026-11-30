"""Analysis of the locked study; reads completed trajectories, never trains."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/gause-assignment-matplotlib')
import csv
import itertools
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.assignment_followup.analyze import interval,stratified_interval,write_csv
from research.assignment_followup.core import event_losses
from .core import n,ARMS,PHASES,sha,save,load_checkpoint
from .study import BASE,HERE,PLAN,read,lock_design

LABELS={'original':'Original GAUSE','gated':'Quality-gated','competence':'Competence-only','matching':'Matching'}
COLORS=dict(zip(ARMS,['#D55E00','#0072B2','#009E73','#CC79A7']))
GROUPS={'0011':'AB | CD','0101':'AC | BD','0110':'AD | BC'}
COMPARISONS=[('gated',a) for a in ('original','competence','matching')]+[('original','matching'),('competence','matching')]


def mapping(trace,arm,stop=400):
    if arm=='matching':return trace['declared_map'][stop-1].copy()
    owners=[]
    for task in range(4):
        blocks=[b for b,r in enumerate(n.SCHEDULE) if r==task and (b+1)*100<=stop]
        end=(blocks[-1]+1)*100;w=trace['winner_id'][end-50:end]
        values,counts=np.unique(w,return_counts=True);top=set(values[counts==counts.max()])
        owners.append(next(int(i) for i in w[::-1] if i in top))
    return np.array(owners)


def main():
    lock=lock_design();out=BASE/'reporting';figures=HERE/'figures';figures.mkdir(exist_ok=True)
    envs=lock['environments']['environments'];seeds=[e['seed'] for e in envs];groups=np.array([e['group'] for e in envs])
    records=[json.loads(s) for s in (out/'runs.jsonl').read_text().splitlines()]
    assert len(records)==96 and len({r['run_id'] for r in records})==96
    lookup={};traces={};events={};run_rows=[];event_rows=[];discovery=[];first_b=[];gradients=[];assignments=[];blocks=[];phases=[];shadows=[]
    for record in records:
        identity=record['identity'];key=tuple(identity[k] for k in ('condition','environment_seed','initialization_seed','arm'))
        assert key not in lookup;lookup[key]=record;folder=out/'runs'/record['run_id']
        for name,expected in record['file_hashes'].items():assert sha(folder/name)==expected
        with np.load(folder/'trace.npz',allow_pickle=False) as z:tr={k:z[k].copy() for k in z.files}
        assert all(np.isfinite(v).all() for v in tr.values())
        np.testing.assert_array_equal(tr['loss'],tr['all_loss'][np.arange(900),tr['server_id']])
        assert tr['loss'][100:].mean()==record['metrics']['mse_primary']
        np.testing.assert_allclose(np.exp(tr['loga']).sum(axis=2),1,atol=1e-13)
        ev=read(folder/'events.json');assert len(ev)==54;traces[key]=tr;events[key]=ev
        common={k:identity[k] for k in ('condition','environment_seed','initialization_seed','group','arm')};common['run_id']=record['run_id']
        run_rows.append(dict(common,**record['metrics'],**record['resources']))
        family=np.array(record['family']);arm=identity['arm']
        dm=mapping(tr,arm);fm=mapping(tr,arm,900)
        grouped=lambda m:bool(np.array_equal(m,family) or np.array_equal(m,1-family))
        discovery.append(dict(common,discovery_map=''.join(map(str,dm)),balanced=int((dm==0).sum()==2),
                              family_grouped=int(grouped(dm)),final_map=''.join(map(str,fm)),final_family_grouped=int(grouped(fm))))
        if identity['condition']=='unchanged':
            first_b.append(dict(common,A_owner=0,B_recipient=int(tr['winner_id'][100]),same_family_A_B=int(family[0]==family[1]),
                                quality0=tr['quality'][100,0],quality1=tr['quality'][100,1],score0=tr['scores'][100,0],score1=tr['scores'][100,1],
                                eligible0=int(tr['eligibility'][100,0]),eligible1=int(tr['eligibility'][100,1]),
                                original_id=int(tr['original_id'][100]),competence_id=int(tr['competence_id'][100]),gated_id=int(tr['gated_id'][100])))
        for e in ev:
            served,best,gap=event_losses(e)
            row=dict(common,block=e['block'],updates=e['updates'],regime=e['regime'],phase=PHASES[int(tr['phase'][100*e['block']])],
                     active_served=served[e['regime']],active_best=best[e['regime']],macro_served=served.mean(),macro_best=best.mean(),macro_serving_gap=gap.mean())
            for task in range(4):
                row[f'task{task}_served']=served[task];row[f'task{task}_best']=best[task];row[f'task{task}_gap']=gap[task]
            for learner in range(2):
                for target in range(5):row[f'learner{learner}_target{target}']=e['matrix'][learner][target]
            event_rows.append(row)
            if e['updates']==100:
                for learner in range(2):
                    for a,b in itertools.combinations(range(4),2):
                        gradients.append(dict(common,block=e['block'],learner=learner,task_a=a,task_b=b,same_family=int(family[a]==family[b]),
                                              cosine=e['gradient_cosines'][learner][a][b]))
        for block,task in enumerate(n.SCHEDULE):
            before=next(e for e in ev if e['block']==block and e['updates']==0)
            after=next(e for e in ev if e['block']==block and e['updates']==100)
            sb,bb,gb=event_losses(before);sa,ba,ga=event_losses(after)
            blocks.append(dict(common,block=block,task=task,phase=PHASES[int(tr['phase'][100*block])],
                               mse=float(tr['loss'][100*block:100*(block+1)].mean()),
                               current_probe_before=sb[task],current_probe_after=sa[task],
                               original_A_before=before['matrix'][before['servers'][0]][0],original_A_after=after['matrix'][after['servers'][0]][0],
                               active_best_before=bb[task],active_best_after=ba[task]))
            for learner in range(2):assignments.append(dict(common,block=block,task=task,learner=learner,updates=int((tr['winner_id'][block*100:(block+1)*100]==learner).sum())))
        for p in (1,2,3):
            ix=np.flatnonzero(tr['phase']==p)
            if not len(ix):continue
            override=tr['gated_id'][ix]!=tr['original_id'][ix];diff=tr['gated_id'][ix]!=tr['competence_id'][ix]
            strict=tr['quality'][ix,tr['gated_id'][ix]]<tr['quality'][ix].max(axis=1)
            valid=ix[ix%100>0];temporal=np.any(tr['eligibility'][valid]!=tr['eligibility'][valid-1],axis=1)
            deltas=[]
            for t in ix:
                active=n.SCHEDULE[t//100];seen=set(n.SCHEDULE[:t//100+1])-{active}
                deltas.extend(tr['dormant_delta'][t,list(sorted(seen))])
                if tr['shadow_applicable'][t]:
                    actual=float(tr['dormant_delta'][t,list(sorted(seen))].mean())
                    alternative=float(tr['shadow_delta'][t,list(sorted(seen))].mean())
                    ac=float(tr['actual_current_best_delta'][t]);al=float(tr['shadow_current_best_delta'][t])
                    dominated=alternative<actual-1e-8 and al<=ac+1e-8
                    shadows.append(dict(common,phase=PHASES[p],round=int(t),task=active,incumbent=int(tr['incumbent'][t]),
                                        incumbent_excluded=int(tr['incumbent_excluded'][t]),actual_winner=int(tr['winner_id'][t]),
                                        alternative_winner=int(tr['original_id'][t]),actual_dormant_delta=actual,alternative_dormant_delta=alternative,
                                        actual_current_best_delta=ac,alternative_current_best_delta=al,locally_dominated=int(dominated)))
            d=np.array(deltas);returns=tr['incumbent'][ix]>=0
            phases.append(dict(common,phase=PHASES[p],rounds=len(ix),mse=float(tr['loss'][ix].mean()),cumulative_error=float(tr['loss'][ix].sum()),
                               gate_override_rate=float(override.mean()),affinity_changes_greedy_rate=float(diff.mean()),
                               affinity_strict_quality_rate=float((diff&strict).mean()),affinity_quality_tie_rate=float((diff&~strict).mean()),
                               singleton_eligibility_rate=float((tr['eligibility'][ix].sum(axis=1)==1).mean()),
                               actual_quality_shortfall_mean=float(tr['quality_shortfall'][ix].mean()),actual_quality_shortfall_max=float(tr['quality_shortfall'][ix].max()),
                               incumbent_excluded_rate=float(tr['incumbent_excluded'][ix].mean()) if returns.all() else '',
                               excluded_original_incumbent_rate=float((tr['incumbent_excluded'][ix].astype(bool)&(tr['original_id'][ix]==tr['incumbent'][ix])).mean()) if returns.all() else '',
                               temporal_eligibility_turnover=float(temporal.mean()),
                               noise_eligibility_disagreement=float(np.any(tr['noise_eligibility'][ix,0]!=tr['noise_eligibility'][ix,1],axis=1).mean()),
                               noise_winner_disagreement=float((tr['noise_gated_id'][ix,0]!=tr['noise_gated_id'][ix,1]).mean()),
                               factual_vs_noise_eligibility=float(np.any(tr['noise_eligibility'][ix]!=tr['eligibility'][ix,None,:],axis=2).mean()),
                               local_damage=float(np.maximum(d,0).sum()),local_positive_transfer=float(np.maximum(-d,0).sum()),
                               local_net_change=float(d.sum()),mean_local_damage=float(np.maximum(d,0).mean()),mean_local_positive_transfer=float(np.maximum(-d,0).mean()),
                               recipient_switches=int(tr['recipient_switch'][ix].sum()),map_switches=int(tr['map_switches'][ix].sum())))
    metrics=list(records[0]['metrics']);means={};aggregate=[];paired=[];pair_lookup={}
    for condition,arm,metric in itertools.product(PLAN['conditions'],ARMS,metrics):
        vals=np.array([np.mean([lookup[condition,s,i,arm]['metrics'][metric] for i in PLAN['initializations']]) for s in seeds]);means[condition,arm,metric]=vals
        lo,hi=interval(vals);aggregate.append(dict(condition=condition,arm=arm,metric=metric,mean=float(vals.mean()),t95_low=lo,t95_high=hi,
            **{f'env{s}':float(v) for s,v in zip(seeds,vals)},**{f'group{g}':float(vals[groups==g].mean()) for g in GROUPS}))
    relkeys=['relative_harm','relative_t95_low','relative_t95_high','relative_t90_low','relative_t90_high','stratified95_low','stratified95_high',
             *[f'env{s}_relative_harm' for s in seeds],*[f'group{g}_relative_harm' for g in GROUPS]]
    for condition,(candidate,baseline),metric in itertools.product(PLAN['conditions'],COMPARISONS,metrics):
        x=means[condition,candidate,metric];y=means[condition,baseline,metric];d=x-y;lo,hi=interval(d)
        row=dict(condition=condition,candidate=candidate,baseline=baseline,metric=metric,candidate_mean=float(x.mean()),baseline_mean=float(y.mean()),
                 difference=float(d.mean()),difference_t95_low=lo,difference_t95_high=hi,environments_improved=int((d<0).sum()),**{k:'' for k in relkeys})
        if np.all(y>0):
            r=d/y;lo,hi=interval(r);l90,h90=interval(r,.90);sl,sh=stratified_interval(r,groups)
            row.update(relative_harm=float(r.mean()),relative_t95_low=lo,relative_t95_high=hi,relative_t90_low=l90,relative_t90_high=h90,
                       stratified95_low=float(sl),stratified95_high=float(sh),**{f'env{s}_relative_harm':float(v) for s,v in zip(seeds,r)},
                       **{f'group{g}_relative_harm':float(r[groups==g].mean()) for g in GROUPS})
        paired.append(row);pair_lookup[condition,candidate,baseline,metric]=row
    decisions={}
    for candidate,baseline in COMPARISONS:
        cells=[]
        for condition in PLAN['conditions']:
            primary=pair_lookup[condition,candidate,baseline,'mse_primary'];protection=[]
            for metric in PLAN['protected_metrics']:
                x=means[condition,candidate,metric];y=means[condition,baseline,metric];harmed=(x-y)>np.maximum(.01,.1*y)
                protection.append(dict(metric=metric,environments_harmed=[s for s,b in zip(seeds,harmed) if b],pass_gate=not bool(harmed.any())))
            protected=all(p['pass_gate'] for p in protection)
            benefit=primary['relative_harm']<=-.10 and primary['relative_t95_high']<0 and primary['environments_improved']>=4 and all(primary[f'group{g}_relative_harm']<0 for g in GROUPS)
            cells.append(dict(condition=condition,relative_primary_harm=primary['relative_harm'],benefit_gate=bool(benefit),protection_gate=protected,
                              joint_benefit=bool(benefit and protected),prediction_noninferiority=bool(primary['relative_t90_high']<.05),
                              prediction_equivalence=bool(primary['relative_t90_low']>-.05 and primary['relative_t90_high']<.05),
                              protected_noninferiority=bool(primary['relative_t90_high']<.05 and protected),protection=protection))
        decisions[candidate+'_vs_'+baseline]=dict(conditions=cells,joint_benefit_both=all(c['joint_benefit'] for c in cells),
                protected_noninferiority_both=all(c['protected_noninferiority'] for c in cells),prediction_equivalence_both=all(c['prediction_equivalence'] for c in cells))
    behavior=[]
    for condition,s,i in itertools.product(PLAN['conditions'],seeds,PLAN['initializations']):
        a=traces[condition,s,i,'gated'];b=traces[condition,s,i,'competence'];ka=(condition,s,i,'gated');kb=(condition,s,i,'competence')
        sa=load_checkpoint(out/'runs'/lookup[ka]['run_id']/'checkpoint.npz')[0];sb=load_checkpoint(out/'runs'/lookup[kb]['run_id']/'checkpoint.npz')[0]
        behavior.append(dict(condition=condition,environment_seed=s,initialization_seed=i,
                             recipient_sequences_identical=int(np.array_equal(a['winner_id'],b['winner_id'])),different_recipient_rounds=int((a['winner_id'][100:]!=b['winner_id'][100:]).sum()),
                             served_losses_identical=int(np.array_equal(a['loss'],b['loss'])),final_parameters_identical=int(np.array_equal(sa['theta'],sb['theta']))))
    phase_aggregate=[]
    for condition,arm,p in itertools.product(PLAN['conditions'],ARMS,('new_task','unchanged_return','changed_return')):
        selected=[r for r in phases if (r['condition'],r['arm'],r['phase'])==(condition,arm,p)]
        if not selected:continue
        row=dict(condition=condition,arm=arm,phase=p)
        for metric in list(phases[0])[7:]:
            values=[r[metric] for r in selected];row[metric]='' if any(v=='' for v in values) else float(np.mean(values))
        phase_aggregate.append(row)
    shadow_aggregate=[]
    for condition,p in itertools.product(PLAN['conditions'],('new_task','unchanged_return','changed_return')):
        for s in seeds:
            selected=[r for r in shadows if (r['condition'],r['phase'],r['environment_seed'])==(condition,p,s)]
            if not selected:continue
            shadow_aggregate.append(dict(condition=condition,phase=p,environment_seed=s,overrides=len(selected),
                locally_dominated=sum(r['locally_dominated'] for r in selected),dominated_fraction=float(np.mean([r['locally_dominated'] for r in selected])),
                mean_dormant_excess_actual=float(np.mean([r['actual_dormant_delta']-r['alternative_dormant_delta'] for r in selected])),
                mean_current_excess_actual=float(np.mean([r['actual_current_best_delta']-r['alternative_current_best_delta'] for r in selected]))))
    tables=dict(run_metrics=run_rows,event_metrics=event_rows,aggregate=aggregate,paired_comparisons=paired,discovery_maps=discovery,
                first_B=first_b,gradient_alignment=gradients,block_assignments=assignments,block_metrics=blocks,phase_metrics=phases,phase_aggregate=phase_aggregate,
                shadow_updates=shadows,shadow_aggregate=shadow_aggregate,learning_behavior_comparison=behavior)
    for name,rows in tables.items():write_csv(out/(name+'.csv'),rows)
    save(out/'decisions.json',decisions)
    save(out/'analysis_validation.json',dict(runs=len(records),events=len(event_rows),source_hash=lock['source_hash'],all_raw_hashes_verified=True,
        all_numeric_traces_finite=True,served_losses_verified=True,shadow_updates=len(shadows),gate_vs_competence_exact_trajectories=sum(r['served_losses_identical'] for r in behavior)))
    table=['| Return | Arm | Primary MSE (after A) | Acquisition MSE | Return MSE | Dormant served | Dormant best |',
           '|---|---|---:|---:|---:|---:|---:|']
    for condition,arm in itertools.product(PLAN['conditions'],ARMS):
        vals=[means[condition,arm,m].mean() for m in ('mse_primary','mse_acquisition','mse_post','dormant_after_A','dormant_after_A_best')]
        table.append('| '+condition+' | '+LABELS[arm]+' | '+' | '.join(f'{v:.5f}' for v in vals)+' |')
    (out/'summary.md').write_text('\n'.join(table)+'\n');print('\n'.join(table))
    plot(figures,seeds,groups,traces,events,means,pair_lookup,phase_aggregate,shadow_aggregate,discovery)


def plot(figures,seeds,groups,traces,events,means,pairs,phase_rows,shadow_rows,discovery):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})
    def export(fig,name):
        fig.savefig(figures/(name+'.png'),bbox_inches='tight');fig.savefig(figures/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    def legend(fig,ax):
        h,l=ax.get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=4,bbox_to_anchor=(.5,0))
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),sharey=True)
    for ax,c in zip(axes,PLAN['conditions']):
        for a in ARMS:
            v=np.mean([traces[c,s,i,a]['loss'][100:] for s in seeds for i in PLAN['initializations']],axis=0)
            ax.plot(np.arange(1,801),v.cumsum(),label=LABELS[a],color=COLORS[a])
        ax.axvline(300,color='.65',ls='--',lw=1);ax.set_title('A returns '+c);ax.set_xlabel('Rounds after common A training');ax.set_ylabel('Cumulative pre-update prediction error')
    legend(fig,axes[0]);fig.suptitle('Conditional four-arm M2 · 6 environments × 2 initializations');fig.tight_layout(rect=(0,.09,1,.95));export(fig,'prediction')
    fig,axes=plt.subplots(3,2,figsize=(12,10),sharey='row')
    for row,b in enumerate(('original','competence','matching')):
        for col,c in enumerate(PLAN['conditions']):
            ax=axes[row,col];r=pairs[c,'gated',b,'mse_primary']
            for j,(s,g) in enumerate(zip(seeds,groups)):ax.scatter(j,100*r[f'env{s}_relative_harm'],color={'0011':'#0072B2','0101':'#D55E00','0110':'#009E73'}[g],s=40)
            mean=100*r['relative_harm'];ax.errorbar(6.2,mean,yerr=[[mean-100*r['relative_t95_low']],[100*r['relative_t95_high']-mean]],fmt='kD',capsize=4)
            ax.axhline(0,color='.5',lw=.8);ax.axhline(-10,color='.7',ls='--');ax.set_xticks(list(range(6))+[6.2],[str(s) for s in seeds]+['Mean\n95% t'],rotation=30,ha='right')
            ax.set_title('Gated vs '+LABELS[b]+' · '+c);ax.set_ylabel('Relative primary MSE harm (%)')
    for g,color in [('0011','#0072B2'),('0101','#D55E00'),('0110','#009E73')]:axes[0,0].scatter([],[],color=color,label=GROUPS[g])
    legend(fig,axes[0,0]);fig.suptitle('Paired environment effects · negative favors gated GAUSE');fig.tight_layout(rect=(0,.05,1,.97));export(fig,'paired_effects')
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),sharey=True)
    panels=[('unchanged','A_after_B','Original A after new B'),('unchanged','dormant_after_A','B/C/D after unchanged A'),('changed','dormant_after_A','B/C/D after changed A')]
    for ax,(c,m,title) in zip(axes,panels):
        best=np.array([means[c,a,m+'_best'].mean() for a in ARMS]);served=np.array([means[c,a,m].mean() for a in ARMS])
        ax.bar(range(4),best,label='Best available learner (offline)',color='#009E73');ax.bar(range(4),served-best,bottom=best,label='Additional causal serving loss',color='#E69F00')
        ax.set_xticks(range(4),[LABELS[a] for a in ARMS],rotation=25,ha='right');ax.set_title(title);ax.set_ylabel('Frozen-probe MSE')
    legend(fig,axes[0]);fig.tight_layout(rect=(0,.08,1,1));export(fig,'retention_decomposition')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax,c in zip(axes,PLAN['conditions']):
        for a in ARMS:
            v=[np.mean([next(e['served'][0] for e in events[c,s,i,a] if e['block']==4 and e['updates']==k) for s in seeds for i in PLAN['initializations']]) for k in n.CHECKPOINTS]
            ax.plot(range(6),v,'o-',ms=3,color=COLORS[a],label=LABELS[a])
        ax.set_xticks(range(6),n.CHECKPOINTS);ax.set_title(c.capitalize()+' A');ax.set_xlabel('Updates on first returning A');ax.set_ylabel('Served A probe MSE')
    legend(fig,axes[0]);fig.tight_layout(rect=(0,.10,1,1));export(fig,'recovery')
    selected=[r for r in phase_rows if r['arm']=='gated'];names=[r['condition']+'\n'+r['phase'].replace('_',' ') for r in selected]
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for ax,metrics,title in zip(axes.ravel(),
      [('gate_override_rate','affinity_changes_greedy_rate'),('singleton_eligibility_rate','incumbent_excluded_rate'),
       ('noise_eligibility_disagreement','noise_winner_disagreement'),('temporal_eligibility_turnover','excluded_original_incumbent_rate')],
      ['Gate overrides and remaining affinity influence','Eligibility and established incumbent exclusion','Independent minibatches at the same model state','Temporal turnover and protection-related overrides']):
        for j,m in enumerate(metrics):
            vals=[100*r[m] if r[m]!='' else np.nan for r in selected]
            ax.bar(np.arange(len(selected))+(j-.5)*.35,vals,width=.35,label=m.replace('_',' '))
        ax.set_xticks(range(len(selected)),names,rotation=20,ha='right');ax.set_ylabel('Rounds (%)');ax.set_title(title);ax.set_ylim(0,ax.get_ylim()[1]*1.28);ax.legend(fontsize=7,loc='upper left')
    fig.suptitle('Gated trajectory diagnostics · descriptive averages, no round-level inference');fig.tight_layout(rect=(0,0,1,.96));export(fig,'gate_diagnostics')
    fig,axes=plt.subplots(1,3,figsize=(14,4.8))
    for ax,(c,p) in zip(axes,[('unchanged','new_task'),('unchanged','unchanged_return'),('changed','changed_return')]):
        rows=[next(r for r in phase_rows if (r['condition'],r['arm'],r['phase'])==(c,a,p)) for a in ARMS]
        x=np.arange(4);ax.bar(x-.18,[r['mean_local_damage'] for r in rows],.36,label='Local loss increase',color='#D55E00')
        ax.bar(x+.18,[r['mean_local_positive_transfer'] for r in rows],.36,label='Local loss decrease',color='#009E73')
        ax.set_xticks(x,[LABELS[a] for a in ARMS],rotation=25,ha='right');ax.set_title(c+' · '+p.replace('_',' '));ax.set_ylabel('Mean per seen dormant-task update')
    legend(fig,axes[0]);fig.tight_layout(rect=(0,.10,1,1));export(fig,'interference')
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    colors={'new_task':'#0072B2','unchanged_return':'#009E73','changed_return':'#D55E00'}
    for ax,c in zip(axes,PLAN['conditions']):
        for p,color in colors.items():
            rows=[r for r in shadow_rows if r['condition']==c and r['phase']==p]
            if rows:ax.scatter([r['mean_current_excess_actual'] for r in rows],[r['mean_dormant_excess_actual'] for r in rows],color=color,label=p.replace('_',' '),s=45)
        ax.axhline(0,color='.6',lw=.8);ax.axvline(0,color='.6',lw=.8);ax.set_xlabel('Actual minus alternative: current-task loss change');ax.set_ylabel('Actual minus alternative: dormant loss change');ax.set_title(c.capitalize())
    legend(fig,axes[1]);fig.suptitle('One-step shadow diagnostic · one point per environment and phase');fig.tight_layout(rect=(0,.10,1,.94));export(fig,'shadow_tradeoff')
    fig,ax=plt.subplots(figsize=(8,4.8));data=np.array([[np.mean([r['family_grouped'] for r in discovery if r['condition']=='unchanged' and r['environment_seed']==s and r['arm']==a]) for a in ARMS] for s in seeds])
    im=ax.imshow(data,vmin=0,vmax=1,cmap='YlGnBu',aspect='auto');ax.set_xticks(range(4),[LABELS[a] for a in ARMS]);ax.set_yticks(range(6),[f'{s} · {GROUPS[g]}' for s,g in zip(seeds,groups)])
    for j in range(6):
        for k in range(4):ax.text(k,j,f'{int(2*data[j,k])}/2',ha='center',va='center',color='white' if data[j,k]>.5 else 'black')
    ax.set_title('Correct functional grouping after first A/B/C/D acquisition');fig.colorbar(im,ax=ax,label='Fraction of two initializations');fig.tight_layout();export(fig,'discovery')


if __name__=='__main__':main()
