"""Frozen reporting analysis; all configurations and all prospective contrasts."""
import csv,json
from pathlib import Path
import numpy as np
from data import ROOT,MATRIX
from statistics import analyze,endpoints,estimate

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    runs=[json.loads(p.read_text()) for p in sorted((ROOT/'results/reporting').glob('*.json'))]
    results=analyze(runs);folder=ROOT/'analysis';folder.mkdir(exist_ok=True)
    (folder/'statistics.json').write_text(json.dumps(results,indent=2)+'\n')
    for key in ['tests','guards','pairs']:write_csv(folder/(key+'.csv'),results[key])
    summary=[];secondary=[];diagnostics=[];resources=[]
    for config in MATRIX:
        rs=[r for r in runs if r['config']==config['id']];assert len(rs)==24
        order_means=[np.mean([r['primary_error'] for r in rs if r['order']==o])*100 for o in range(811001,811013)]
        st=estimate(order_means)
        retained=[100*np.mean(list(endpoints(r).values()))/550 for r in rs]
        summary.append(dict(config=config['id'],primary_error_percent=st['mean_pp'],conditional_order_lower=st['lower'],conditional_order_upper=st['upper'],mean_20_endpoint_error_percent=float(np.mean(retained)),mean_example_error_percent=float(np.mean([r['example_error'] for r in rs])*100),mean_ce=float(np.mean([r['mean_ce'] for r in rs])),lr=rs[0]['lr']))
        resources.append(dict(config=config['id'],mean_complete_cpu=float(np.mean([r['process_cpu_seconds'] for r in rs])),mean_learner_cpu=float(np.mean([r['learner_cpu_seconds'] for r in rs])),mean_evaluator_cpu=float(np.mean([r['evaluator_cpu_seconds'] for r in rs])),max_scratch_bytes=max(r['scratch_peak_bytes'] for r in rs),manager_bytes=max(r['persistent_bytes']['manager'] for r in rs),weight_bytes=rs[0]['persistent_bytes']['weights'],mean_replay_accesses=float(np.mean([r['work']['replay_accesses'] for r in rs])),mean_total_hidden_unit_examples=float(np.mean([r['work']['current_forward_units']+r['work']['replay_forward_units']+r['work']['current_backward_units']+r['work']['replay_backward_units'] for r in rs]))))
        for r in rs:
            for snap in r['snapshots']:
                for b in snap['buckets']:
                    route=b['served_route'];context=b['context'];group=b['groups']['primary'];module=b['removal']
                    diagnostics.append(dict(config=config['id'],order=r['order'],initialization=r['initialization'],episode=snap['episode'],bucket=context+1,served_route=route,observed=b['observed'],served_error=group['macro_error'][route],best_complete_path_error=min(group['macro_error']),mean_removal_ce_increase=float(np.mean([x['ce_increase'] for x in module])),mean_useful_example_fraction=float(np.mean([x['useful_example_fraction'] for x in module]))))
                    for name,g in b['groups'].items():
                        secondary.append(dict(config=config['id'],order=r['order'],initialization=r['initialization'],episode=snap['episode'],bucket=context+1,group=name,examples=sum(g['counts']),macro_error=None if g['macro_error'] is None else g['macro_error'][route],example_error=g['example_error'][route],mean_ce=g['mean_ce'][route]))
    write_csv(folder/'configuration_summary.csv',summary);write_csv(folder/'resources.csv',resources);write_csv(folder/'secondary_snapshots.csv',secondary);write_csv(folder/'diagnostics.csv',diagnostics)
    claims={}
    for rule in ['sgd','agem']:
        tests=[t for t in results['tests'] if t['candidate']=='C_'+rule]
        claims[rule]=dict(segmentation_supported=next(t for t in tests if t['reference']=='F_'+rule)['success'],package_supported=all(t['success'] for t in tests if t['reference']!='F_'+rule))
    (folder/'summary.json').write_text(json.dumps(dict(configurations=summary,resources=resources,claims=claims),indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    figdir=ROOT/'figures';figdir.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,7));ts=results['tests'];ys=np.arange(len(ts))
    ax.axvline(0,color='.4',lw=1);ax.axvline(-2,color='#2b7b65',ls='--',lw=1,label='Required 2-point improvement')
    for i,row in enumerate(ts):
        ax.plot([row['lower'],row['upper']],[i,i],color='#255e91');ax.plot(row['mean_pp'],i,'o',color='#255e91')
    ax.set_yticks(ys,[r['comparison'].replace('_vs_',' vs ') for r in ts]);ax.invert_yaxis();ax.set_xlabel('C minus reference: prediction error (percentage points)');ax.set_title('All 16 prospective comparisons — ordinary 95% order intervals');ax.legend(loc='best');fig.tight_layout()
    fig.savefig(figdir/'prediction_effects.png',dpi=180);fig.savefig(figdir/'prediction_effects.svg');plt.close(fig)
    labels=list(endpoints(runs[0]));harm=np.array([[max(g['difference_pp'] for g in results['guards'] if g['comparison']==row['comparison'] and g['endpoint']==endpoint) for endpoint in labels] for row in ts])
    fig,ax=plt.subplots(figsize=(12,7));image=ax.imshow(harm,aspect='auto',cmap='RdBu_r',vmin=-max(2,float(np.max(np.abs(harm)))),vmax=max(2,float(np.max(np.abs(harm)))))
    ax.set_yticks(ys,[r['comparison'].replace('_vs_',' vs ') for r in ts]);ax.set_xticks(np.arange(20),labels,rotation=65,ha='right');ax.set_title('Largest retention harm over 12 orders at each endpoint; limit +2 points');fig.colorbar(image,ax=ax,label='C minus reference error (points)');fig.tight_layout();fig.savefig(figdir/'retention_guards.png',dpi=180);fig.savefig(figdir/'retention_guards.svg');plt.close(fig)
    print(json.dumps(dict(reporting_trajectories=len(runs),tests=len(ts),guards=len(results['guards']),claims=claims)),flush=True)

if __name__=='__main__':main()
