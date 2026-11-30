"""Prospectively specified paired analysis; environment is the independent unit."""
import csv,gzip,json,math
from collections import defaultdict
import numpy as np
from scipy.stats import t as student
from .common import ROOT,save,gzjson,check_lock
from .metrics import summarize,ORIGINAL_GUARDS,CAL_GUARDS

def csvwrite(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)

def interval(values,alpha=.05):
    x=np.asarray(values,float);mean=float(x.mean());se=float(x.std(ddof=1)/np.sqrt(len(x)))
    delta=float(student.ppf(1-alpha/2,len(x)-1))*se
    p=float(2*student.sf(abs(mean/se),len(x)-1)) if se else (1. if mean==0 else 0.)
    return dict(mean=mean,lower=mean-delta,upper=mean+delta,se=se,p=p,n=len(x))

def holm(rows):
    previous=0.
    for rank,i in enumerate(sorted(range(len(rows)),key=lambda j:rows[j]['p'])):
        previous=max(previous,min(1.,(len(rows)-rank)*rows[i]['p']));rows[i]['holm_p']=previous

def aggregate(runs):
    grouped=defaultdict(list)
    for run in runs:
        i=run['identity'];grouped[(i['family'],i['condition'],i['rule'],i['policy'],i['environment'])].append(run)
    output=[]
    for (family,condition,rule,policy,env),rr in sorted(grouped.items()):
        assert len(rr)==2 and len({r['identity']['initialization'] for r in rr})==2
        keys=set.intersection(*(set(r['metrics']) for r in rr))
        values={k:float(np.mean([r['metrics'][k] for r in rr])) for k in sorted(keys)
                if all(isinstance(r['metrics'][k],(int,float,bool)) for r in rr)}
        output.append(dict(family=family,condition=condition,rule=rule,policy=policy,environment=env,**values))
    return output

def comparisons(envrows,cfg):
    groups=defaultdict(dict)
    for r in envrows:groups[(r['family'],r['condition'],r['rule'],r['policy'])][r['environment']]=r
    strata={e['seed']:e['group'] for e in cfg['original_environments']}
    rows=[];paired=[];guards=[]
    for family,condition in (('original','unchanged'),('original','changed'),('calibration','versioned')):
        for rule in ('sgd','agem'):
            for candidate,reference,kind in (('nonempty','balanced','primary'),('unrestricted','balanced','primary'),('nonempty','unrestricted','secondary')):
                identity=dict(family=family,condition=condition,rule=rule,candidate=candidate,reference=reference,comparison_family=kind)
                cand=groups[family,condition,rule,candidate];ref=groups[family,condition,rule,reference];assert cand.keys()==ref.keys() and len(ref)==12
                effects=[];deltas=[];local=[]
                for e in sorted(ref):
                    a=cand[e];b=ref[e];effect=(a['mse_primary']-b['mse_primary'])/b['mse_primary'];effects.append(effect);deltas.append(a['mse_primary']-b['mse_primary'])
                    failures=[]
                    for endpoint in (ORIGINAL_GUARDS if family=='original' else CAL_GUARDS):
                        tolerance=max(.01,.1*b[endpoint]);change=a[endpoint]-b[endpoint];passed=change<=tolerance
                        g=dict(**identity,environment=e,endpoint=endpoint,candidate_loss=a[endpoint],reference_loss=b[endpoint],difference=change,tolerance=tolerance,passed=bool(passed));guards.append(g)
                        if not passed:failures.append(endpoint)
                    row=dict(**identity,environment=e,stratum=strata.get(e,''),candidate_mse=a['mse_primary'],reference_mse=b['mse_primary'],relative_effect=effect,absolute_difference=deltas[-1],retention_pass=not failures,failed_guards=len(failures))
                    paired.append(row);local.append(row)
                ci=interval(effects);sim=interval(effects,.05/(12 if kind=='primary' else 6));aci=interval(deltas)
                stratum_means={s:float(np.mean([r['relative_effect'] for r in local if r['stratum']==s])) for s in sorted(set(r['stratum'] for r in local))} if family=='original' else {}
                rows.append(dict(**identity,**ci,simultaneous_lower=sim['lower'],simultaneous_upper=sim['upper'],absolute_difference=aci['mean'],absolute_lower=aci['lower'],absolute_upper=aci['upper'],
                    candidate_mse=float(np.mean([a['mse_primary'] for a in cand.values()])),reference_mse=float(np.mean([b['mse_primary'] for b in ref.values()])),
                    improving_environments=sum(x<0 for x in effects),retention_failed_environments=sum(not r['retention_pass'] for r in local),retention_failed_endpoints=sum(r['failed_guards'] for r in local),stratum_means=stratum_means))
    for kind in ('primary','secondary'):holm([r for r in rows if r['comparison_family']==kind])
    for r in rows:
        r['practical_pass']=r['mean']<=-.1;r['uncertainty_pass']=r['upper']<0 and r['holm_p']<.05
        r['consistency_pass']=r['improving_environments']>=8 and all(x<0 for x in r['stratum_means'].values())
        r['retention_pass']=r['retention_failed_environments']==0
        r['joint_success']=r['practical_pass'] and r['uncertainty_pass'] and r['consistency_pass'] and r['retention_pass']
    return rows,paired,guards

def plots(envrows,comparisons_,curve_rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})
    contexts=(('original','unchanged'),('original','changed'),('calibration','versioned'));policies=('balanced','nonempty','unrestricted');colors=('#386cb0','#f1a340','#7b3294')
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,(family,condition) in zip(axes,contexts):
        for j,policy in enumerate(policies):
            ys=[];es=[]
            for rule in ('sgd','agem'):
                values=[r['mse_primary'] for r in envrows if (r['family'],r['condition'],r['rule'],r['policy'])==(family,condition,rule,policy)]
                ci=interval(values);ys.append(ci['mean']);es.append(ci['upper']-ci['mean'])
            ax.bar(np.arange(2)+(j-1)*.24,ys,.23,yerr=es,color=colors[j],label=policy,capsize=2)
        ax.set_xticks([0,1],['SGD','A-GEM']);ax.set_title(f'{family}: {condition}');ax.set_ylabel('Causal prediction MSE; 95% t interval')
    axes[0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'prediction.png');plt.close(fig)
    primary=[r for r in comparisons_ if r['comparison_family']=='primary'];fig,ax=plt.subplots(figsize=(10,6))
    for j,r in enumerate(primary):
        x=100*r['mean'];ax.errorbar(x,j,xerr=[[100*(r['mean']-r['lower'])],[100*(r['upper']-r['mean'])]],fmt='o',color=colors[policies.index(r['candidate'])])
    ax.axvline(0,color='black',lw=.8);ax.axvline(-10,color='grey',ls='--');ax.set_yticks(range(12),[f"{r['family']} {r['condition']} / {r['rule']} / {r['candidate']}" for r in primary]);ax.set_xlabel('Paired relative effect vs balanced (%); lower is better; unadjusted 95% CI');ax.invert_yaxis();fig.tight_layout();fig.savefig(out/'paired_effects.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4));splitcolors=('#762a83','#af8dc3','#ddd','#7fbf7b','#1b7837')
    for ax,(family,condition) in zip(axes,contexts):
        combinations=[(rule,p) for rule in ('sgd','agem') for p in policies];bottom=np.zeros(6)
        for count in range(5):
            y=np.array([np.mean([r[f'ownership_{count}_{4-count}_fraction'] for r in envrows if (r['family'],r['condition'],r['rule'],r['policy'])==(family,condition,rule,p)]) for rule,p in combinations])
            ax.bar(np.arange(6),y,bottom=bottom,color=splitcolors[count],label=f'{count}/{4-count}');bottom+=y
        ax.set_xticks(range(6),[f'{rule}\n{p}' for rule,p in combinations],rotation=60,ha='right',fontsize=7);ax.set_ylim(0,1);ax.set_title(f'{family}: {condition}');ax.set_ylabel('Fraction of post-prefix ownership maps')
    axes[0].legend(ncol=3,fontsize=7);fig.tight_layout();fig.savefig(out/'ownership.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,(family,condition) in zip(axes,contexts):
        for j,p in enumerate(policies):
            for rule,marker in (('sgd','o'),('agem','s')):
                rr=[r for r in envrows if (r['family'],r['condition'],r['rule'],r['policy'])==(family,condition,rule,p)]
                ax.scatter([r['expert0_update_fraction'] for r in rr],[r['expert0_serve_fraction'] for r in rr],s=20,alpha=.6,color=colors[j],marker=marker,label=f'{p} {rule}')
        ax.plot([0,1],[0,1],':',color='grey');ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_title(f'{family}: {condition}');ax.set_xlabel('Expert 0 update fraction');ax.set_ylabel('Expert 0 serving fraction')
    axes[0].legend(fontsize=6);fig.tight_layout();fig.savefig(out/'utilization.png');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,6),sharex=True)
    for ri,rule in enumerate(('sgd','agem')):
        for ci,cap in enumerate((0,4)):
            ax=axes[ri,ci]
            for j,p in enumerate(policies):
                rr=[r for r in curve_rows if r['family']=='calibration' and r['rule']==rule and r['policy']==p and r['capability']==cap and r['updates']==100]
                for kind,style in (('served','-'),('best','--')):
                    y=[np.mean([r[kind] for r in rr if r['visit']==v]) for v in range(12)]
                    ax.plot(range(1,13),y,style,color=colors[j],label=f'{p} {kind}')
            ax.set_title(f'{rule} / A{0 if cap==0 else 1} retained-version probes');ax.set_ylabel('Visit-end loss');ax.set_xlabel('Visit');ax.set_xticks(range(1,13))
    axes[0,0].legend(ncol=2,fontsize=6);fig.tight_layout();fig.savefig(out/'version_retention.png');plt.close(fig)

def main():
    check_lock();cfg=json.loads((ROOT/'configs/protocol.json').read_text());out=ROOT/'analysis';out.mkdir(exist_ok=True);figures=ROOT/'figures';figures.mkdir(exist_ok=True)
    paths=sorted((ROOT/'results/reporting').iterdir());assert len(paths)==432
    runs=[];episodes=[];acquisitions=[];coverage=[];versions=[];curve_rows=[]
    for path in paths:
        run,ep,ac,co,ve,cu=summarize(path);runs.append(run);episodes.extend(ep);acquisitions.extend(ac);coverage.extend(co);versions.extend(ve)
        for c in cu:
            for cap in range(5):
                curve_rows.append(dict(**run['identity'],visit=c['visit'],updates=c['updates'],t=c['t'],active_capability=c['capability'],capability=cap,expert0=c['losses'][0][cap],expert1=c['losses'][1][cap],served=c['served'][cap],best=c['best'][cap]))
    gzjson(out/'run_metrics.json.gz',runs)
    envrows=aggregate(runs);assert len(envrows)==216;csvwrite(out/'environment_metrics.csv',envrows)
    comparison,paired,guards=comparisons(envrows,cfg)
    save(out/'comparisons.json',comparison);csvwrite(out/'comparisons.csv',[{**r,'stratum_means':json.dumps(r['stratum_means'],sort_keys=True)} for r in comparison])
    for name,rows in (('paired_environments',paired),('retention_guards',guards),('ownership_episodes',episodes),('expert_acquisition',acquisitions),('capability_coverage',coverage),('version_recovery',versions),('probe_curves',curve_rows)):
        csvwrite(out/f'{name}.csv.gz',rows)
    csvwrite(out/'resources.csv',[dict(**r['identity'],cpu_seconds=r['cpu_seconds'],**r['resources']) for r in runs])
    group=defaultdict(list)
    for r in envrows:group[r['family'],r['condition'],r['rule'],r['policy']].append(r)
    means=[]
    for keys,rr in sorted(group.items()):
        metrics={k:float(np.mean([r[k] for r in rr])) for k in rr[0] if k not in ('family','condition','rule','policy','environment')}
        means.append(dict(zip(('family','condition','rule','policy'),keys),**metrics))
    save(out/'group_means.json',means)
    # Post-hoc descriptive case selection is explicit; it is not another test.
    cases=[]
    for family,condition in (('original','unchanged'),('original','changed'),('calibration','versioned')):
        for rule in ('sgd','agem'):
            eligible=[r for r in paired if r['family']==family and r['condition']==condition and r['rule']==rule and r['candidate']=='unrestricted' and r['reference']=='balanced']
            case=max(eligible,key=lambda r:r['relative_effect']);e=case['environment']
            case=dict(case,selection='largest unrestricted relative prediction harm in context/rule, descriptive',policy_diagnostics=[r for r in envrows if r['family']==family and r['condition']==condition and r['rule']==rule and r['environment']==e])
            cases.append(case)
    save(out/'concentration_cases.json',cases)
    plots(envrows,comparison,curve_rows,figures)
    save(out/'analysis_summary.json',dict(trajectories=len(runs),environment_rows=len(envrows),primary_contrasts=12,secondary_contrasts=6,
        primary_successes=[r for r in comparison if r['comparison_family']=='primary' and r['joint_success']],
        paired_environment_rows=len(paired),retention_endpoint_checks=len(guards),ownership_episodes=len(episodes),expert_acquisition_rows=len(acquisitions),coverage_rows=len(coverage),version_rows=len(versions),curve_rows=len(curve_rows)))
    print(json.dumps(dict(runs=len(runs),primary_successes=sum(r['joint_success'] for r in comparison if r['comparison_family']=='primary'))),flush=True)
if __name__=='__main__':main()
