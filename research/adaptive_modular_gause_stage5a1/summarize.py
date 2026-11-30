"""Locked exploratory summaries: paired initializations and six environment units."""
import csv,gzip,json
from collections import defaultdict
import numpy as np
from .core import NAMES,age_bin,spearman
from .scan import ROOT,save,check_lock

def csvwrite(path,rows):
    rows=list(rows)
    if not rows:return
    keys=list(dict.fromkeys(k for x in rows for k in x))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)
def mean(v):return float(np.mean(v)) if len(v) else None
def ratio(a,b):return float(a/b) if b else None

def summarize_group(group):
    n=group['n'];out={k:float(v) for k,v in group.items()}
    for key in ('absolute_error','bias','gap_abs_error','gap_bias','gap_magnitude_error','selection_regret','wrong','reference_gap','fallback','cost_mae','gain_error','assignment_regret','agrees_EMA','agrees_reference','agrees_last_actual','changes_EMA_recipient','changes_last_recipient'):
        if key in group:out[key+'_mean']=group[key]/n
    if 'wrong_gap_sum' in group:out['wrong_gap_mean']=ratio(group['wrong_gap_sum'],group['wrong'])
    return out

def environment_means(rows,dimensions):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in dimensions)].append(r)
    out=[]
    for key,rs in sorted(groups.items()):
        row=dict(zip(dimensions,key));row['initializations']=len(rs)
        for k in rs[0]:
            if k in dimensions or k=='initialization':continue
            vs=[r[k] for r in rs if isinstance(r[k],(float,int)) and r[k] is not None]
            if len(vs):row[k]=mean(vs)
        out.append(row)
    return out

def main():
    check_lock();out=ROOT/'results/tables';out.mkdir(exist_ok=True)
    cap=defaultdict(lambda:defaultdict(float));match=defaultdict(lambda:defaultdict(float));strata=defaultdict(lambda:defaultdict(float))
    paired=defaultdict(lambda:defaultdict(float));fall=defaultdict(lambda:defaultdict(float));correlation=defaultdict(lambda:defaultdict(list));experts=defaultdict(lambda:defaultdict(float))
    for r in map(json.loads,gzip.open(ROOT/'results/raw/competence.jsonl.gz','rt')):
        base=(r['environment'],r['initialization'],r['rule'])
        for x in r['candidates']:
            f=fall[base+(x['estimator'],)];f['requests']+=1;f['unobserved']+=not r['observed'];f['fallback']+=x['unavailable_fallback'];f['known_requests']+=r['observed'];f['known_fallback']+=r['observed'] and x['unavailable_fallback'];f['active_ema_by_design']+=x['active_ema_by_design']
        if not r['eligible']:continue
        ps=r['discovery_pair'];g=paired[base];g['n']+=1
        for key in ('variance','independent_variance','covariance','paired_se','independent_se'):g[key+'_sum']+=ps[key]
        g['positive_covariance']+=ps['covariance']>1e-12;g['negative_covariance']+=ps['covariance']< -1e-12
        g['paired_smaller']+=ps['variance']<ps['independent_variance']-1e-12
        g['paired_larger']+=ps['variance']>ps['independent_variance']+1e-12
        g['reference_near_tie']+=r['reference_near_tie']
        g['discovery_uncertain_sign']+=abs(ps['delta'])<=2*ps['paired_se']
        g['paired_interval_contains_reference']+=abs(ps['delta']-r['reference_delta'])<=2*ps['paired_se']
        if not r['active']:
            c=correlation[base];c['gap_error'].append(r['candidates'][0]['gap_abs_error']);c['elapsed_age'].append(r['ema_elapsed_age']);c['model_age'].append(r['max_model_age'])
            c['absolute_error'].append(mean(r['candidates'][0]['absolute_errors']))
        for x in r['candidates']:
            metrics=dict(absolute_error=mean(x['absolute_errors']),bias=mean(x['signed_errors']),
              gap_abs_error=x['gap_abs_error'],gap_bias=x['gap_bias'],gap_magnitude_error=x['gap_magnitude_error'],
              selection_regret=x['selection_regret'],wrong=float(x['wrong']),wrong_gap_sum=x['wrong_reference_gap'] or 0.,
              reference_gap=abs(r['reference_delta']),fallback=float(x['unavailable_fallback']))
            g=cap[base+(x['estimator'],)];g['n']+=1
            for k,v in metrics.items():g[k]+=v
            groups={'phase':'active' if r['active'] else 'dormant','capability':str(r['capability']),
             'acquisition':r['phase'],'current_phase':r['current_phase'],'observation_age':age_bin(r['observation_age']),
             'elapsed_age':age_bin(r['ema_elapsed_age']),'model_age':age_bin(r['max_model_age']),
             'joint_elapsed_model':age_bin(r['ema_elapsed_age'])+' / '+age_bin(r['max_model_age']),
             'reference_gap':r['reference_gap_bin'],'reference_near_tie':str(r['reference_near_tie'])}
            for kind,value in groups.items():
                g=strata[base+(x['estimator'],kind,value)];g['n']+=1
                for k,v in metrics.items():g[k]+=v
            for i in range(2):
                for kind,value in [('expert',str(i)),('expert_model_age',str(i)+' / '+age_bin(r['model_update_ages'][i]))]:
                    g=experts[base+(x['estimator'],kind,value)];g['n']+=1;g['absolute_error']+=x['absolute_errors'][i];g['bias']+=x['signed_errors'][i]
    for r in map(json.loads,gzip.open(ROOT/'results/raw/matching.jsonl.gz','rt')):
        base=(r['environment'],r['initialization'],r['rule'])
        for x in r['candidates']:
            for scope in (['all','primary'] if r['primary'] else ['all']):
                g=match[base+(x['estimator'],scope)];g['n']+=1
                for key in ('cost_mae','gain_error','assignment_regret','agrees_EMA','agrees_reference','agrees_last_actual','changes_EMA_recipient','changes_last_recipient'):g[key]+=x[key]
    dims=('environment','initialization','rule','estimator')
    cr=[dict(zip(dims,k),**summarize_group(v)) for k,v in sorted(cap.items())]
    mr=[dict(zip(dims+('scope',),k),**summarize_group(v)) for k,v in sorted(match.items())]
    sr=[dict(zip(dims+('stratum','group'),k),**summarize_group(v)) for k,v in sorted(strata.items())]
    er=[dict(zip(dims+('stratum','group'),k),**summarize_group(v)) for k,v in sorted(experts.items())]
    ce=environment_means(cr,('environment','rule','estimator'));me=environment_means(mr,('environment','rule','estimator','scope'))
    se=environment_means(sr,('environment','rule','estimator','stratum','group'));ee=environment_means(er,('environment','rule','estimator','stratum','group'))
    csvwrite(out/'competence_by_run.csv',cr);csvwrite(out/'competence_by_environment.csv',ce)
    csvwrite(out/'matching_by_run.csv',mr);csvwrite(out/'matching_by_environment.csv',me)
    csvwrite(out/'strata_by_run.csv',sr);csvwrite(out/'strata_by_environment.csv',se);csvwrite(out/'expert_strata.csv',ee)
    csvwrite(out/'fallbacks.csv',[dict(zip(dims,k),**v) for k,v in sorted(fall.items())])
    pr=[dict(zip(('environment','initialization','rule'),k),**v) for k,v in sorted(paired.items())];csvwrite(out/'paired_variance.csv',pr)
    corr=[]
    for k,v in sorted(correlation.items()):
        for metric in ('gap_error','absolute_error'):
            corr.append(dict(zip(('environment','initialization','rule'),k),metric=metric,n=len(v[metric]),
                elapsed_spearman=spearman(v['elapsed_age'],v[metric]),model_spearman=spearman(v['model_age'],v[metric])))
    csvwrite(out/'age_correlations_by_run.csv',corr)
    co=environment_means(corr,('environment','rule','metric'));csvwrite(out/'age_correlations_by_environment.csv',co)
    resources=json.loads((ROOT/'results/scan_checks.json').read_text())['resources'];csvwrite(out/'resources_by_run.csv',resources)
    index={(r['environment'],r['rule'],r['estimator']):r for r in ce}
    mindex={(r['environment'],r['rule'],r['estimator']):r for r in me if r['scope']=='primary'}
    sindex={(r['environment'],r['rule'],r['estimator']):r for r in se if r['stratum']=='phase' and r['group']=='dormant'}
    envs=sorted({r['environment'] for r in ce});paired_rows=[];gates=[];overview=[]
    for rule in ('sgd','agem'):
        for name in NAMES:
            c=[index[e,rule,name] for e in envs];m=[mindex[e,rule,name] for e in envs]
            overview.append(dict(rule=rule,estimator=name,absolute_MAE=mean([x['absolute_error_mean'] for x in c]),
              gap_MAE=mean([x['gap_abs_error_mean'] for x in c]),ranking_error=mean([x['wrong_mean'] for x in c]),
              selection_regret=mean([x['selection_regret_mean'] for x in c]),assignment_regret=mean([x['assignment_regret_mean'] for x in m]),
              map_agreement_with_EMA=mean([x['agrees_EMA_mean'] for x in m]),reference_map_agreement=mean([x['agrees_reference_mean'] for x in m])))
            if name=='A_EMA':continue
            base=[index[e,rule,'A_EMA'] for e in envs];mbase=[mindex[e,rule,'A_EMA'] for e in envs]
            gains={};passes={}
            for label,metric,aa,bb in [('selection','selection_regret_mean',c,base),('assignment','assignment_regret_mean',m,mbase),('gap','gap_abs_error_mean',c,base)]:
                old=mean([x[metric] for x in bb]);new=mean([x[metric] for x in aa]);gains[label]=None if old<=1e-12 else (old-new)/old
                gains[label+'_improved_environments']=sum(x[metric]<y[metric]-1e-12 for x,y in zip(aa,bb))
                gains[label+'_harm_environments']=sum(x[metric]>1.2*y[metric]+1e-12 for x,y in zip(aa,bb))
            dr=[sindex[e,rule,name] for e in envs];db=[sindex[e,rule,'A_EMA'] for e in envs]
            dormant_gain=1-mean([x['absolute_error_mean'] for x in dr])/mean([x['absolute_error_mean'] for x in db])
            dormant_improved=sum(x['absolute_error_mean']<y['absolute_error_mean']-1e-12 for x,y in zip(dr,db))
            cost_key=name[0]+'_ratio';cost=max(r[cost_key] for r in resources if r['rule']==rule)
            passed=bool(gains['selection'] is not None and gains['assignment'] is not None and gains['gap'] is not None and
                gains['selection']>=.1 and gains['assignment']>=.1 and gains['gap']>=-.05 and
                gains['selection_improved_environments']>=4 and gains['assignment_improved_environments']>=4 and
                gains['selection_harm_environments']==0 and gains['assignment_harm_environments']==0 and cost<=.1)
            gates.append(dict(rule=rule,estimator=name,**gains,dormant_MAE_gain=dormant_gain,dormant_improved_environments=dormant_improved,
              estimation_only_gate=bool(dormant_gain>=.1 and dormant_improved>=4),max_extra_forward_fraction=cost,comparative_gate=passed))
            for e in envs:
                x=index[e,rule,name];a=index[e,rule,'A_EMA'];y=mindex[e,rule,name];b=mindex[e,rule,'A_EMA']
                paired_rows.append(dict(environment=e,rule=rule,estimator=name,
                  absolute_MAE_change=x['absolute_error_mean']-a['absolute_error_mean'],gap_MAE_change=x['gap_abs_error_mean']-a['gap_abs_error_mean'],
                  ranking_error_change=x['wrong_mean']-a['wrong_mean'],selection_regret_change=x['selection_regret_mean']-a['selection_regret_mean'],
                  assignment_regret_change=y['assignment_regret_mean']-b['assignment_regret_mean']))
    csvwrite(out/'overview.csv',overview);csvwrite(out/'paired_environment_differences.csv',paired_rows);csvwrite(out/'practical_gates.csv',gates)
    passers=[name for name in NAMES[1:] if all(x['comparative_gate'] for x in gates if x['estimator']==name)]
    save(ROOT/'results/findings.json',dict(exploratory=True,independent_environments=6,overview=overview,gates=gates,
        candidates_passing_both_rules=passers,recommend_future_policy_review=bool(passers)))
    # Standard standalone scientific plots; no fitted line or outcome-driven binning.
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,rule in zip(axs,('sgd','agem')):
        selected=[x for x in overview if x['rule']==rule]
        ax.scatter([x['selection_regret'] for x in selected],[x['assignment_regret'] for x in selected],s=70)
        for x in selected:ax.annotate(x['estimator'],(x['selection_regret'],x['assignment_regret']),xytext=(4,5),textcoords='offset points',fontsize=8)
        ax.margins(.3);ax.set(xlabel='Capability-selection regret',ylabel='Balanced assignment-cost regret',title=rule.upper()+' · lower is better')
    fig.savefig(out/'comparative_decisions.png',dpi=180);fig.savefig(out/'comparative_decisions.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,rule in zip(axs,('sgd','agem')):
        for j,name in enumerate(NAMES[1:]):
            vals=[x['assignment_regret_change'] for x in paired_rows if x['rule']==rule and x['estimator']==name]
            ax.scatter([j]*6,vals,s=35,alpha=.7)
        ax.axhline(0,color='gray',ls=':');ax.set(xticks=range(3),xticklabels=['Discovery','Phase','50/50 blend'],ylabel='Assignment regret minus EMA',title=rule.upper()+' · one point per environment')
    fig.savefig(out/'environment_assignment.png',dpi=180);fig.savefig(out/'environment_assignment.pdf');plt.close(fig)
    print(json.dumps(dict(overview=overview,gates=gates,candidates_passing_both_rules=passers),indent=2))
if __name__=='__main__':main()
