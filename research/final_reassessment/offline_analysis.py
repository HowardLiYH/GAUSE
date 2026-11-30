"""Saved-data diagnostics and analytic examples only. No model training or policy rollout."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/gause-assignment-matplotlib')
import csv,json,itertools
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr,t as tdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.privileged_rollout.study import BASE,PLAN,baseline_rows,old,lock_design
from research.privileged_rollout.analyze import write_csv,estimation,LABELS,COLORS,ARMS
from research.interference_allocation.core import PHASES,sha,save,n
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'

def table(rows,fields):
    return '\n'.join(['| '+' | '.join(fields)+' |','|'+'|'.join(['---']*len(fields))+'|']+['| '+' | '.join(str(r[k]) for k in fields)+' |' for r in rows])

def main():
    lock_design();OUT.mkdir(exist_ok=True);figs=HERE/'figures';figs.mkdir(exist_ok=True)
    records=baseline_rows()+[json.loads(x) for x in (BASE/'reporting/runs.jsonl').read_text().splitlines()]
    switch=[];samerows=[];mechanisms=[];sources={};resource=[];traces={}
    for rec in records:
        ident=rec['identity'];arm=ident['arm'];common={k:ident[k] for k in ('condition','environment_seed','initialization_seed','arm')}
        folder=(BASE if arm=='privileged' else old.BASE)/'reporting/runs'/rec['run_id']
        for file,h in rec['file_hashes'].items():assert sha(folder/file)==h
        sources[str(folder.relative_to(HERE.parents[1]))+'/summary.json']=sha(folder/'summary.json')
        with np.load(folder/'trace.npz',allow_pickle=False) as z:tr={k:z[k].copy() for k in z.files}
        traces[tuple(common.values())]=tr
        resource.append(dict(common,**rec['resources']))
        for phase in (1,2,3):
            ix=np.flatnonzero(tr['phase']==phase)
            if not len(ix):continue
            blocklist=sorted(set(ix//100));within=0;react=0;streaks=[];dominant=[];split=[]
            for b in blocklist:
                ids=tr['winner_id'][b*100:(b+1)*100];changes=np.flatnonzero(ids[1:]!=ids[:-1])+1
                within+=len(changes);react+=int(tr['recipient_switch'][100*b]);streaks.extend(np.diff(np.r_[0,changes,100]));dom=np.bincount(ids,minlength=2).max()/100;dominant.append(dom);split.append(dom<1)
            assert within+react==int(tr['recipient_switch'][ix].sum())
            switch.append(dict(common,phase=PHASES[phase],rounds=len(ix),blocks=len(blocklist),within_block_flips=within,reactivation_changes=react,task_recipient_switches=within+react,mean_contiguous_streak=float(np.mean(streaks)),median_contiguous_streak=float(np.median(streaks)),mean_block_dominant_fraction=float(np.mean(dominant)),fraction_blocks_split=float(np.mean(split)),mse=float(tr['loss'][ix].mean())))
        if arm!='privileged':continue
        for phase in (1,2,3):
            ix=np.flatnonzero(tr['phase']==phase)
            if not len(ix):continue
            reference=tr['reference_utility'][ix];rowix=np.arange(len(ix));actual=tr['winner_id'][ix];practical=tr['practical_utility_id'][ix];refchoice=tr['reference_utility_id'][ix]
            commonphase=dict(common,phase=PHASES[phase],rounds=len(ix))
            for prefix,label,choice in [('estimated','fresh_256',actual),('practical','FIFO_same_state',practical)]:
                data=[dict(estimated_damage=float(tr[prefix+'_damage'][tt,j]),reference_damage=float(tr['reference_damage'][tt,j]),estimated_gain=float(tr[prefix+'_gain'][tt,j]),reference_gain=float(tr['reference_gain'][tt,j])) for tt in ix for j in range(2)]
                samerows.append(dict(commonphase,estimator=label,**estimation(data),choice_agreement_with_reference=float(np.mean(choice==refchoice)),reference_utility_shortfall=float(np.mean(reference.max(axis=1)-reference[rowix,choice])),mean_chosen_reference_damage=float(np.mean(tr['reference_damage'][ix][rowix,choice])),disagreement_with_actual_fresh_choice=float(np.mean(choice!=actual))))
            # U + P equals empirical all-observed-task population-loss reduction. Independent probes only.
            before=np.min(tr['diagnostic_before'][ix],axis=1)
            after=np.min(tr['reference_after'][ix],axis=2)
            for tt in ix:
                b=tt//100;targets=n.current_targets(b,ident['condition']=='changed');seen=set(n.SCHEDULE[:b+1])
                for j in range(2):
                    reduction=sum(np.min(tr['diagnostic_before'][tt,:,targets[s]])-np.min(tr['reference_after'][tt,j,:,targets[s]]) for s in seen)
                    np.testing.assert_allclose(reduction,tr['reference_utility'][tt,j]+tr['reference_transfer'][tt,j],rtol=0,atol=1e-12)
            transfer=tr['reference_transfer'][ix];full=reference+transfer;bestu=refchoice;bestfull=full.argmax(axis=1)
            allneg=tr['all_negative'][ix].astype(bool);net=full[rowix,actual]
            mechanisms.append(dict(commonphase,estimated_all_negative_rate=float(allneg.mean()),all_negative_and_reference_net_harm_rate=float(np.mean(allneg&(net<0))),reference_net_harm_given_estimated_all_negative=float(np.mean(net[allneg]<0)) if allneg.any() else '',reference_total_population_improvement=float(net.mean()),omitted_positive_transfer=float(transfer[rowix,actual].mean()),independent_U_choice_differs_total_loss_choice=float(np.mean(bestu!=bestfull)),independent_total_loss_shortfall_from_omitting_transfer=float(np.mean(full.max(axis=1)-full[rowix,bestu])),zero_population_gain_with_individual_improvement=float(np.mean((tr['estimated_gain'][ix]==0)&(tr['individual_gain'][ix]>1e-8)))))
    write_csv(OUT/'switching_by_run_phase.csv',switch);write_csv(OUT/'same_state_estimators_by_run.csv',samerows);write_csv(OUT/'objective_diagnostics_by_run.csv',mechanisms)
    def aggregate(rows,groupkeys,skip=()):
        groups={}
        for row in rows:groups.setdefault(tuple(row[k] for k in groupkeys),[]).append(row)
        out=[]
        for key,rr in groups.items():
            vals={}
            for k,v in rr[0].items():
                if k in (*groupkeys,'environment_seed','initialization_seed',*skip) or isinstance(v,str):continue
                vals[k]=float(np.mean([r[k] for r in rr if r[k]!='']))
            out.append(dict(zip(groupkeys,key),**vals))
        return out
    switchagg=aggregate(switch,('condition','arm','phase'));sameagg=aggregate(samerows,('condition','phase','estimator'),('arm',));mechagg=aggregate(mechanisms,('condition','phase'),('arm',))
    for name,rr in [('switching_aggregate',switchagg),('same_state_estimators_aggregate',sameagg),('objective_diagnostics_aggregate',mechagg)]:write_csv(OUT/(name+'.csv'),rr)
    # Every environment gets equal weight; two initializations averaged first. Six observations per correlation.
    assoc=[];paired=[]
    for cond in PLAN['conditions']:
        for a,b in [('privileged','matching'),('utility','matching'),('privileged','utility')]:
            for phase in (PHASES[1],PHASES[2],PHASES[3]):
                for s in PLAN['environments']:
                    aa=[r for r in switch if (r['condition'],r['arm'],r['environment_seed'],r['phase'])==(cond,a,s,phase)];bb=[r for r in switch if (r['condition'],r['arm'],r['environment_seed'],r['phase'])==(cond,b,s,phase)]
                    if not aa:continue
                    assert len(aa)==len(bb)==2
                    am=np.mean([r['mse'] for r in aa]);bm=np.mean([r['mse'] for r in bb]);delta=np.mean([r['within_block_flips'] for r in aa])-np.mean([r['within_block_flips'] for r in bb])
                    paired.append(dict(condition=cond,candidate=a,baseline=b,phase=phase,environment_seed=s,additional_within_block_flips=float(delta),relative_MSE_harm=float((am-bm)/bm)))
                rr=[r for r in paired if (r['condition'],r['candidate'],r['baseline'],r['phase'])==(cond,a,b,phase)]
                if not rr:continue
                x=[r['additional_within_block_flips'] for r in rr];y=[r['relative_MSE_harm'] for r in rr]
                assoc.append(dict(condition=cond,candidate=a,baseline=b,phase=phase,environments=len(rr),spearman=float(spearmanr(x,y).statistic) if np.std(x)>0 and np.std(y)>0 else '',causal_identification=False))
    write_csv(OUT/'switching_paired_environment.csv',paired);write_csv(OUT/'switching_associations.csv',assoc)
    # Resource means across the 24 conceptual complete runs per arm, with privileged sampler included.
    res=[]
    for a in ARMS:
        rr=[r for r in resource if r['arm']==a]
        mean=lambda k:float(np.mean([r[k] for r in rr]))
        res.append(dict(arm=a,native_step_CPU_seconds=mean('native_cpu_seconds'),sampler_CPU_seconds=mean('sampler_cpu_seconds') if a=='privileged' else 0,native_plus_sampler_CPU_seconds=float(np.mean([r['native_cpu_seconds']+r.get('sampler_cpu_seconds',0) for r in rr])),observer_round_CPU_seconds=mean('observer_round_cpu_seconds'),forward_examples=mean('native_forward_examples'),gradient_calls=mean('native_gradients'),ordinary_observations=28800,additional_privileged_observations=mean('additional_privileged_observations') if a=='privileged' else 0,persistent_numeric_bytes=mean('persistent_numeric_bytes'),parameters=mean('parameters')))
    write_csv(OUT/'resources.csv',res)
    # Analytic counterexamples: closed formulas, not SGD simulations or experiments.
    eta=.1;rates=np.array([.9,.6]);curvatures=(1-np.sqrt(rates))/(2*eta)
    greedy=np.array([.9**k for k in range(5)]);investment=np.array([min(1.,2*.6**k) for k in range(5)])
    assert np.isclose(greedy[:4].sum(),3.439) and np.isclose(investment[:4].sum(),3.152)
    assert all(2*.6>q for q in greedy)
    T=lambda x,target,h:(1-h)*x+h*target
    aa,bb,h,x=1.,-2.,.1,.3
    np.testing.assert_allclose(T(T(x,aa,h),bb,h)-T(T(x,bb,h),aa,h),h*h*(bb-aa),atol=1e-14)
    analytical=dict(type='algebraic checks only; no training runs',learning_rate=eta,quadratic_a_squared=curvatures.tolist(),SGD_loss_multipliers=rates.tolist(),initial_losses=[1,2],greedy_best_losses=greedy.tolist(),investing_best_losses=investment.tolist(),greedy_four_round_preupdate_sum=float(greedy[:4].sum()),investing_four_round_preupdate_sum=float(investment[:4].sum()),positive_transfer_example=dict(G=[.1,.08],D=[.05,.08],P=[0,.2],U=[.05,0],total_reduction=[.05,.2]),sum_damage_switch_tie_old_task_count=5,mandatory_negative_U=[-.03,-.01],commutator_value=float(h*h*(bb-aa)))
    save(OUT/'analytic_checks.json',analytical)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    axes[0].plot(range(5),greedy,'o-',label='Greedy immediate population gain',color='#0072B2');axes[0].plot(range(5),investment,'o-',label='Invest in initially weaker learner',color='#D55E00');axes[0].set(xlabel='Committed updates',ylabel='Best learner loss',title='Analytic quadratic counterexample');axes[0].legend(fontsize=8)
    axes[1].bar(['Greedy','Investment'],[greedy[:4].sum(),investment[:4].sum()],color=['#0072B2','#D55E00']);axes[1].set(ylabel='Sum of four pre-update best losses',title='Same four-update budget');fig.suptitle('Illustrative mathematics, not an additional GAUSE experiment');fig.tight_layout(rect=(0,0,1,.93));fig.savefig(figs/'investment_counterexample.png',dpi=170,bbox_inches='tight');fig.savefig(figs/'investment_counterexample.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    use=[('unchanged','new_task'),('unchanged','unchanged_return'),('changed','unchanged_return'),('changed','changed_return')];labs=['Acquisition\n300 rounds','Unchanged returns\n500 rounds','B/C/D after drift\n300 rounds','Changed A\n200 rounds']
    for j,a in enumerate(['matching','utility','privileged']):
        rr=[next(r for r in switchagg if (r['condition'],r['phase'],r['arm'])==(cond,phase,a)) for cond,phase in use]
        axes[0].bar(np.arange(4)+(j-1)*.24,[r['within_block_flips'] for r in rr],width=.24,color=COLORS[a],label=LABELS[a]);axes[1].bar(np.arange(4)+(j-1)*.24,[r['mean_block_dominant_fraction'] for r in rr],width=.24,color=COLORS[a])
    for ax in axes:ax.set_xticks(range(4),labs);ax.tick_params(axis='x',labelsize=8)
    axes[0].set(ylabel='Mean within-block recipient flips',title='Timing of allocation changes');axes[1].set(ylabel='Mean block share to dominant recipient',ylim=(0,1.05),title='How concentrated each training block was');axes[0].legend(fontsize=8);fig.suptitle('Saved trajectories: descriptive association, no switching intervention');fig.tight_layout(rect=(0,0,1,.92));fig.savefig(figs/'switching_and_continuity.png',dpi=170,bbox_inches='tight');fig.savefig(figs/'switching_and_continuity.pdf',bbox_inches='tight');plt.close(fig)
    save(OUT/'offline_verification.json',dict(passed=True,runs=120,new_training_runs=0,switch_phase_rows=len(switch),same_state_estimator_rows=len(samerows),objective_rows=len(mechanisms),paired_switching_rows=len(paired),same_state_G_D_P_identity_checked=True,analytic_counterexamples_checked=True,source_summary_hashes=sources,script_hash=sha(Path(__file__))))
    print(json.dumps(dict(resources=res,switching=[r for r in switchagg if r['arm'] in ('matching','utility','privileged')],same_state=sameagg,objective=mechagg,associations=assoc),indent=2))

if __name__=='__main__':main()
