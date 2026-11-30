"""Paired environmental analysis, validity checks, mechanism diagnostics and figures."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'research/linear_pilot/results/matplotlib_cache'))
import csv,hashlib,itertools,json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .core import ARMS,SCHEDULE,dormant_mask

BASE=ROOT/'research/neural_pilot';OUT=BASE/'results/reporting';FIG=BASE/'figures'
LABELS={'fixed':'Fixed','selected_fixed':'Selected fixed','competence':'Competence','v4_derived':'V4-derived','matching':'Adaptive matching','monolith':'Shared monolith'}
COLORS={'fixed':'#56B4E9','selected_fixed':'#0072B2','competence':'#E69F00','v4_derived':'#009E73','matching':'#D55E00','monolith':'#777777'}

def write_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(path,x):path.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def ci3(vals):
    x=np.asarray(vals);samples=np.array([x[list(i)].mean() for i in itertools.product(range(3),repeat=3)])
    return np.quantile(samples,[.025,.975]).tolist()
def max_streak(mask):
    best=now=0
    for flag in mask:
        now=now+1 if flag else 0;best=max(best,now)
    return best

def main():
    FIG.mkdir(exist_ok=True)
    runs=[json.loads(x) for x in (OUT/'runs.jsonl').read_text().splitlines()]
    assert len(runs)==144 and len({r['run_id'] for r in runs})==144
    lookup={};traces={};evlookup={};event_rows=[];run_rows=[];mechanisms=[];grads=[];assignment_rows=[];serving_rows=[]
    for r in runs:
        i=r['identity'];a,c,es,seed,arm=[i[k] for k in ('architecture','condition','environment_seed','initialization_seed','arm')]
        key=(a,c,es,seed,arm);assert key not in lookup;lookup[key]=r
        folder=OUT/'runs'/r['run_id']
        for name,h in r['file_hashes'].items():assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==h
        with np.load(folder/'trace.npz',allow_pickle=False) as z:tr={k:z[k].copy() for k in z.files}
        n=1 if arm=='monolith' else 2
        for name,v in tr.items():
            if name in ('all_loss','scores','diagnostic_before','diagnostic_after'):assert np.isfinite(v[:,:n]).all()
            else:assert np.isfinite(v).all()
        assert r['resources']['trainable_parameters']==448 and r['resources']['gradient_updates']==900
        assert sum(sum(x) for x in r['update_counts'])==900
        np.testing.assert_allclose(tr['loss'],tr['all_loss'][np.arange(900),tr['server_id']],rtol=0,atol=0)
        assert tr['loss'].mean()==r['metrics']['mse']
        np.testing.assert_allclose(np.exp(tr['loga']).sum(axis=2),1,atol=1e-13)
        traces[key]=tr;ev=json.loads((folder/'events.json').read_text());evlookup[key]=ev;assert len(ev)==54
        common={'run_id':r['run_id'],'architecture':a,'condition':c,'environment_seed':es,'initialization_seed':seed,'arm':arm}
        run_rows.append(dict(common,**r['metrics'],**r['resources']))
        for e in ev:
            row=dict(common,block=e['block'],updates=e['updates'],t=e['t'],regime=e['regime'],return_event=int(e['block']>=4),
                     return_mse=e['served'][e['regime']],macro_mse=float(np.mean(e['served'])),
                     **{f'task{j}_mse':e['served'][j] for j in range(4)})
            for learner in range(2):
                for target in range(5):row[f'learner{learner}_target{target}']=e['matrix'][learner][target] if learner<n else ''
            event_rows.append(row)
            if e['block']==4 and e['updates']==100:
                current=np.asarray(e['matrix'])[:,e['targets']]
                best=float(current[:,1:].min(axis=0).mean());served=float(np.mean(e['served'][1:]))
                serving_rows.append(dict(common,served_dormant=served,best_available_dormant=best,serving_gap=served-best))
            if e['updates']==100:
                family=np.array(r['family']);cos=np.array(e['gradient_cosines'])
                for learner in range(n):
                    for u,v in itertools.combinations(range(4),2):
                        grads.append(dict(common,block=e['block'],learner=learner,task_a=u,task_b=v,
                                          same_family=int(family[u]==family[v]),cosine=float(cos[learner,u,v])))
        regimes=np.repeat(SCHEDULE,100);seen=dormant_mask(regimes)
        delta=tr['dormant_delta'][seen]
        np.testing.assert_allclose(np.maximum(delta,0).sum(),r['metrics']['dormant_positive_damage_sum'])
        bad=[];gaps=[]
        if n==2:
            for t in range(900):
                label=regimes[t];target=4 if c=='changed' and t>=400 and label==0 else label
                vals=tr['diagnostic_before'][t,:,target];win=tr['winner_id'][t]
                gap=vals[win]-vals.min();gaps.append(gap);bad.append(gap>.1)
            streak=max(max_streak(bad[b*100:(b+1)*100]) for b in range(9))
            family=np.array(r['family']);owner=tr['assignment'][-1]
            same=[owner[u]==owner[v] for u,v in itertools.combinations(range(4),2) if family[u]==family[v]]
            different=[owner[u]!=owner[v] for u,v in itertools.combinations(range(4),2) if family[u]!=family[v]]
            cap_alignment=float(np.mean(owner==family)) if a=='heterogeneous' else None
        else:streak=0;same=[True,True];different=[False]*4;cap_alignment=None
        mechanisms.append(dict(common,positive_damage_sum=float(np.maximum(delta,0).sum()),
                               positive_transfer_sum=float(np.maximum(-delta,0).sum()),net_dormant_change=float(delta.sum()),
                               competence_mismatch_rounds=sum(bad),max_mismatch_streak=streak,
                               same_family_coassigned=float(np.mean(same)),different_family_separated=float(np.mean(different)),
                               activation_family_alignment=cap_alignment,serving_tie_effect=float((tr['loss']-tr['tie_expected_loss']).mean()),
                               recipient_switches=int(tr['recipient_switch'].sum())))
        for block in range(9):
            for learner in range(n):
                assignment_rows.append(dict(common,block=block,task=SCHEDULE[block],learner=learner,
                                            updates=int((tr['winner_id'][block*100:(block+1)*100]==learner).sum())))
    for arch,cond,es,seed in itertools.product(('homogeneous','heterogeneous'),('unchanged','changed'),(1101,1102,1103),(2201,2202)):
        assert len({lookup[arch,cond,es,seed,arm]['stream_hash'] for arm in ARMS})==1
    write_csv(OUT/'run_metrics.csv',run_rows);write_csv(OUT/'event_metrics.csv',event_rows)
    write_csv(OUT/'mechanism_metrics.csv',mechanisms);write_csv(OUT/'gradient_alignment.csv',grads);write_csv(OUT/'block_assignments.csv',assignment_rows)
    write_csv(OUT/'serving_diagnostic.csv',serving_rows)
    metrics=('mse','zero_shot_all','zero_shot_unchanged','dormant_after_A','final_macro','tie_expected_mse')
    envmeans={};aggregate=[]
    for a,c,arm in itertools.product(('homogeneous','heterogeneous'),('unchanged','changed'),ARMS):
        for m in metrics:
            vals=[np.mean([lookup[a,c,es,seed,arm]['metrics'][m] for seed in (2201,2202)]) for es in (1101,1102,1103)]
            envmeans[a,c,arm,m]=np.array(vals);lo,hi=ci3(vals)
            aggregate.append({'architecture':a,'condition':c,'arm':arm,'metric':m,'mean':float(np.mean(vals)),
                              'env1101':vals[0],'env1102':vals[1],'env1103':vals[2],'cluster_ci_low':lo,'cluster_ci_high':hi,'independent_environments':3})
    write_csv(OUT/'aggregate.csv',aggregate)
    pairs=[]
    for a,c,base in itertools.product(('homogeneous','heterogeneous'),('unchanged','changed'),[x for x in ARMS if x!='v4_derived']):
        for m in metrics:
            x=envmeans[a,c,'v4_derived',m];y=envmeans[a,c,base,m];d=x-y;lo,hi=ci3(d)
            pairs.append({'architecture':a,'condition':c,'baseline':base,'metric':m,'gause_mean':float(x.mean()),'baseline_mean':float(y.mean()),
                          'difference':float(d.mean()),'relative_improvement':float(1-x.mean()/y.mean()),
                          'env1101_difference':d[0],'env1102_difference':d[1],'env1103_difference':d[2],
                          'cluster_ci_low':lo,'cluster_ci_high':hi,'environments_improved':int((d<0).sum())})
    write_csv(OUT/'paired_comparisons.csv',pairs)
    decisions={}
    for arch in ('homogeneous','heterogeneous'):
        primary=[];protection=[];negative=[]
        for cond,base in itertools.product(('unchanged','changed'),('fixed','selected_fixed','matching','competence')):
            x=envmeans[arch,cond,'v4_derived','mse'];y=envmeans[arch,cond,base,'mse']
            improvement=1-x.mean()/y.mean();better=int((x<y).sum())
            primary.append({'condition':cond,'baseline':base,'relative_improvement':float(improvement),'environments_improved':better,
                            'pass':bool(improvement>=.10 and better>=2)})
            if base in ('selected_fixed','matching') and improvement<=-.10 and (x>y).sum()>=2:
                negative.append({'condition':cond,'baseline':base,'relative_harm':float(-improvement)})
            for m in ('zero_shot_unchanged','dormant_after_A'):
                x=envmeans[arch,cond,'v4_derived',m];y=envmeans[arch,cond,base,m]
                harm=x-y>np.maximum(.01,.10*y)
                protection.append({'condition':cond,'baseline':base,'metric':m,'environments_harmed':int(harm.sum()),'pass':not bool(harm.any())})
        positive=all(r['pass'] for r in primary+protection)
        classification='positive screening evidence' if positive else 'negative screening evidence' if negative else 'inconclusive'
        decisions[arch]={'classification':classification,'primary_comparisons':primary,'protection_comparisons':protection,'negative_triggers':negative}
    save(OUT/'decisions.json',decisions)
    # Every main plotted line averages environment means, not treating checkpoints as replicates.
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})
    def export(fig,name):
        fig.savefig(FIG/(name+'.png'),bbox_inches='tight');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,sharey=True)
    for row,a in enumerate(('homogeneous','heterogeneous')):
        for col,c in enumerate(('unchanged','changed')):
            ax=axes[row,col]
            for arm in ARMS:
                vals=np.mean([traces[a,c,es,s,arm]['loss'] for es in (1101,1102,1103) for s in (2201,2202)],axis=0)
                ax.plot(np.arange(1,901),vals.cumsum(),label=LABELS[arm],color=COLORS[arm])
            for t in range(100,900,100):ax.axvline(t,color='.9',lw=.6)
            ax.set_title(f'{a.capitalize()} · A returns {c}')
            if col==0:ax.set_ylabel('Cumulative pre-update MSE')
            if row==1:ax.set_xlabel('Round (one SGD update)')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=6,bbox_to_anchor=(.5,-.02))
    fig.suptitle('144-run neural go/no-go · 3 environments × 2 initializations per cell')
    fig.tight_layout(rect=(0,.04,1,.96));export(fig,'prequential')
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharey=True)
    comparators=('fixed','selected_fixed','competence','matching','monolith')
    for row,a in enumerate(('homogeneous','heterogeneous')):
        for col,c in enumerate(('unchanged','changed')):
            ax=axes[row,col]
            for j,base in enumerate(comparators):
                ds=envmeans[a,c,'v4_derived','mse']-envmeans[a,c,base,'mse']
                for env,value in enumerate(ds):
                    ax.scatter(j+(env-1)*.10,value,color=('#0072B2','#D55E00','#009E73')[env],
                               marker=('o','s','^')[env],label=str(1101+env) if j==0 else None)
                ax.plot([j-.23,j+.23],[ds.mean()]*2,color='black',lw=2)
            ax.axhline(0,color='.5',lw=.8);ax.set_xticks(range(5),[LABELS[v] for v in comparators],rotation=20,ha='right')
            ax.set_title(f'{a.capitalize()} · {c}');ax.set_ylabel('V4-derived minus comparator MSE')
    axes[0,1].legend(title='Environment');fig.suptitle('Paired environment means · below zero favors V4-derived; black bars = mean')
    fig.tight_layout(rect=(0,0,1,.96));export(fig,'paired_environments')
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for row,a in enumerate(('homogeneous','heterogeneous')):
        for col,c in enumerate(('unchanged','changed')):
            ax=axes[row,col]
            for arm in ARMS:
                vals=[]
                for k in (0,1,5,20,50,100):
                    vals.append(np.mean([next(e['served'][0] for e in evlookup[a,c,es,s,arm] if e['block']==4 and e['updates']==k)
                                         for es in (1101,1102,1103) for s in (2201,2202)]))
                ax.plot(range(6),vals,'o-',ms=3,label=LABELS[arm],color=COLORS[arm])
            ax.set_xticks(range(6),(0,1,5,20,50,100));ax.set_title(f'{a.capitalize()} · {c}')
            ax.set_ylabel('Independent A-probe MSE');ax.set_xlabel('Updates since first A return')
    fig.legend(handles,labels,loc='lower center',ncol=6,bbox_to_anchor=(.5,-.02));fig.suptitle('Frozen zero-shot return and recovery')
    fig.tight_layout(rect=(0,.04,1,.96));export(fig,'recovery')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,a in zip(axes,('homogeneous','heterogeneous')):
        x=np.arange(6)
        for shift,c in ((-.18,'unchanged'),(.18,'changed')):
            ys=[envmeans[a,c,arm,'zero_shot_unchanged'].mean() for arm in ARMS]
            ax.bar(x+shift,ys,width=.34,label=c,alpha=.75)
        ax.set_xticks(x,[LABELS[v] for v in ARMS],rotation=25,ha='right');ax.set_title(a.capitalize())
        ax.set_ylabel('Unchanged-target zero-shot return MSE')
    axes[1].legend(title='A condition');fig.tight_layout();export(fig,'retention')
    # Representative predeclared reporting seed, not a cherry-picked best run.
    fig,axes=plt.subplots(5,1,figsize=(12,8),sharex=True)
    for ax,arm in zip(axes,ARMS[:-1]):
        tr=traces['heterogeneous','changed',1101,2201,arm]
        mat=tr['assignment'].T.astype(float);mat[mat<0]=np.nan
        ax.imshow(mat,aspect='auto',interpolation='nearest',vmin=0,vmax=1,cmap='coolwarm',extent=(0,900,3.5,-.5))
        ax.set_yticks(range(4),['A','B','C','D']);ax.set_ylabel(LABELS[arm],rotation=0,ha='right',labelpad=15)
        for t in range(100,900,100):ax.axvline(t,color='white',lw=.5)
    axes[-1].set_xlabel('Round; blue = tanh identity 0, red = ReLU identity 1; blank = unseen task')
    fam=lookup['heterogeneous','changed',1101,2201,'fixed']['family']
    fig.suptitle(f'Last actual training recipient per task · env 1101, init 2201 · families {fam}')
    fig.tight_layout(rect=(0,0,1,.96));export(fig,'assignments')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,a in zip(axes,('homogeneous','heterogeneous')):
        x=np.arange(6)
        for key,shift,color,label in [('positive_damage_sum',-.18,'#D55E00','Loss increases'),('positive_transfer_sum',.18,'#0072B2','Loss decreases')]:
            vals=[np.mean([m[key] for m in mechanisms if m['architecture']==a and m['condition']=='changed' and m['arm']==arm]) for arm in ARMS]
            ax.bar(x+shift,vals,.34,label=label,color=color)
        ax.set_xticks(x,[LABELS[v] for v in ARMS],rotation=25,ha='right');ax.set_title(a.capitalize());ax.set_ylabel('Summed local dormant-probe loss changes')
    axes[1].legend();fig.suptitle('Measured effects of updates on previously seen inactive tasks')
    fig.tight_layout();export(fig,'interference')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,a in zip(axes,('homogeneous','heterogeneous')):
        for shift,same,color,label in [(-.18,1,'#0072B2','Same family'),(.18,0,'#D55E00','Different families')]:
            vals=[np.mean([g['cosine'] for g in grads if g['architecture']==a and g['condition']=='changed' and g['arm']==arm and g['same_family']==same]) for arm in ARMS]
            ax.bar(np.arange(6)+shift,vals,.34,color=color,label=label)
        ax.axhline(0,color='black',lw=.7);ax.set_xticks(range(6),[LABELS[v] for v in ARMS],rotation=25,ha='right')
        ax.set_ylabel('Mean held-out gradient cosine');ax.set_title(a.capitalize())
    axes[1].legend();fig.suptitle('Offline gradient alignment at block ends; no allocator access')
    fig.tight_layout();export(fig,'gradient_alignment')
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True)
    for ax,arm in zip(axes.flat,ARMS):
        e=next(v for v in evlookup['heterogeneous','changed',1101,2201,arm] if v['block']==4 and v['updates']==100)
        matrix=np.asarray(e['matrix'])[:,e['targets']]
        im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=2,cmap='magma_r');ax.set_title(LABELS[arm])
        ax.set_xticks(range(4),['A new','B','C','D']);ax.set_yticks(range(matrix.shape[0]))
        for row,col in np.ndindex(matrix.shape):ax.text(col,row,f'{matrix[row,col]:.2f}',ha='center',va='center',color='white' if matrix[row,col]>1 else 'black')
    fig.suptitle('Held-out competence after changed A · env 1101, init 2201')
    fig.tight_layout(rect=(0,0,1,.95));export(fig,'competence_matrices')
    lines=['| Architecture | A returns | Allocation | Pre-update MSE | Unchanged-target return MSE | Dormant B/C/D after A |',
           '|---|---|---|---:|---:|---:|']
    for a,c,arm in itertools.product(('homogeneous','heterogeneous'),('unchanged','changed'),ARMS):
        lines.append(f'| {a} | {c} | {LABELS[arm]} | '+ ' | '.join(f'{envmeans[a,c,arm,m].mean():.5f}' for m in ('mse','zero_shot_unchanged','dormant_after_A'))+' |')
    (OUT/'summary.md').write_text('\n'.join(lines)+'\n')
    validation={'runs':144,'independent_environments':3,'initializations_per_environment':2,'event_rows':len(event_rows),
                'source_hash':runs[0]['identity']['source_hash'],'all_hashes_verified':True,'matched_streams':True,
                'all_budgets_448_parameters_900_updates':True,'preupdate_served_loss_matches':True,'all_valid_numeric_fields_finite':True}
    save(OUT/'validation.json',validation)
    print('\n'.join(lines));print({a:d['classification'] for a,d in decisions.items()});print(json.dumps(validation,indent=2))

if __name__=='__main__':main()
