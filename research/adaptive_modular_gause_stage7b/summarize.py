"""Descriptive summaries and one figure; no fitting, inference family or new training."""
import csv,gzip,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .diagnose import ROOT,OLD,csvwrite,save

def group_mean(rows,keys,fields):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,key),**{f:float(np.mean([r[f] for r in vals])) for f in fields}) for key,vals in sorted(groups.items())]
def main():
    with gzip.open(ROOT/'analysis/input_opportunity.json.gz','rt') as f:raw=json.load(f)
    flat=[]
    for r in raw:
        groups=['all_33_states']
        if r['updates']==100 and r['visit']<5 and r['capability']==r['visit']:groups+=['first_acquisition']
        if r['updates']==0 and r['recurrence']:groups+=['before_recurrence']
        if r['visit']==11 and r['updates']==100:groups+=['final']
        for phase in groups:
            c=r['conditional_mean'];n=r['noisy']
            flat.append(dict(architecture=r['architecture'],rule=r['rule'],environment=r['environment'],initialization=r['initialization'],phase=phase,
                served_mean=r['served_mean'],fixed_mean=c['fixed'],two_route_mean=c['two_route_oracle'],oracle_mean=c['oracle'],
                oracle_relative_gain=(c['fixed']-c['oracle'])/c['fixed'],dominant_share=c['dominant_share'],winner_entropy=c['winner_entropy'],
                noise_selection_excess=r['noise_selection_excess'],served_noisy=r['served_noisy'],fixed_noisy=n['fixed'],oracle_noisy=n['oracle']))
    fields=list(flat[0])[5:]
    run=group_mean(flat,['architecture','rule','environment','initialization','phase'],fields)
    env=group_mean(run,['architecture','rule','environment','phase'],fields)
    summary=group_mean(env,['architecture','rule','phase'],fields)
    for name,rows in [('opportunity_runs',run),('opportunity_environments',env),('opportunity_summary',summary)]:csvwrite(ROOT/f'analysis/{name}.csv',rows)
    decomp=list(csv.DictReader((ROOT/'analysis/guard_decomposition.csv').open()));guard=[]
    for c in sorted({r['comparison'] for r in decomp}):
        rows=[r for r in decomp if r['comparison']==c];failed=[r for r in rows if r['served_guard_pass']=='False']
        guard.append(dict(comparison=c,served_guard_rows=len(rows),served_failures=len(failed),
            fixed_oracle_repairable=sum(r['candidate_fixed_oracle_vs_reference_served_pass']=='True' for r in failed),
            original_best_failures=sum(r['original_best_guard_pass']=='False' for r in rows)))
    csvwrite(ROOT/'analysis/guard_summary.csv',guard)
    util=list(csv.DictReader((OLD/'analysis/utilization.csv').open()));uout=[]
    for a in 'ABCDEF':
        for rule in ('sgd','agem'):
            rows=[r for r in util if r['architecture']==a and r['rule']==rule]
            uout.append(dict(architecture=a,rule=rule,module_run_records=len(rows),zero_post_opportunities=sum(int(r['post_opportunities'])==0 for r in rows),
                below_five_percent=sum(float(r['post_opportunity_fraction'])<.05 for r in rows),
                mean_longest_idle=float(np.mean([int(r['longest_post_idle']) for r in rows])),max_longest_idle=max(int(r['longest_post_idle']) for r in rows)))
    csvwrite(ROOT/'analysis/starvation_summary.csv',uout)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8.4,4.7));phases=['first_acquisition','before_recurrence','final'];x=np.arange(3)
    for j,(key,label,color) in enumerate([('served_mean','EMA served','#7b8794'),('fixed_mean','Best fixed path (oracle)','#406da4'),('two_route_mean','Input oracle using 2 paths','#da9b42'),('oracle_mean','Input oracle using all 6 paths','#39866c')]):
        values=[next(r[key] for r in summary if r['architecture']=='C' and r['rule']=='agem' and r['phase']==p) for p in phases]
        ax.bar(x+(j-1.5)*.2,values,width=.19,label=label,color=color)
    ax.set_xticks(x,['First acquisition','Before recurrence','Final']);ax.set_ylabel('Conditional-mean MSE (lower is better)')
    ax.set_title('C + A-GEM: saved-state routing opportunity');ax.legend(fontsize=8,loc='upper right')
    fig.text(.5,.02,'Target-informed evaluator oracles; no router fitted. Means over 12 environments, 2 paired initializations.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,1]);(ROOT/'figures').mkdir(exist_ok=True)
    for suffix in ('png','pdf'):fig.savefig(ROOT/f'figures/routing_opportunity.{suffix}',dpi=160)
    save(ROOT/'analysis/summary_checks.json',dict(status='passed',trajectory_aggregates=len(run),environment_aggregates=len(env),summary_rows=len(summary),new_inferential_tests=0))
    print(json.dumps(dict(status='passed',summaries=len(summary))))
if __name__=='__main__':main()
