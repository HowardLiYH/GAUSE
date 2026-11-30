"""Prospectively specified descriptive analysis; environmental units, no tuning."""
import csv,gzip,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
from .runner import ROOT,write_json
ESTIMATORS=('A_EMA','B_discovery','C_freshness','D_audit')
THRESHOLDS=(.25,.5,.75)

def csv_write(path,rows):
    rows=list(rows)
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def ratio(n,d): return n/d if d else None
def age_bin(a):
    if a is None or a<0:return 'unobserved'
    return '0' if a==0 else '1-10' if a<=10 else '11-100' if a<=100 else '101-300' if a<=300 else '>300'
def main():
    out=ROOT/'results/analysis';out.mkdir(exist_ok=True)
    totals=defaultdict(lambda:defaultdict(float));confusion=defaultdict(int);strata=defaultdict(lambda:defaultdict(float));audit=defaultdict(lambda:defaultdict(int));cached=defaultdict(int)
    uncertainty=defaultdict(lambda:defaultdict(float));population=defaultdict(int);versions=[];runs=[]
    trajectories=sorted((ROOT/'results/development').glob('*/summary.json'))
    if len(trajectories)!=24:raise ValueError('Expected exactly 24 complete trajectories')
    for sp in trajectories:
        summary=json.loads(sp.read_text());p=sp.parent;env=summary['environment'];rule=summary['rule'];ini=summary['initialization']
        tr=[json.loads(x) for x in gzip.open(p/'trace.jsonl.gz','rt')]
        runs.append(dict(environment=env,initialization=ini,rule=rule,served_loss=float(np.mean([x['served_loss'] for x in tr])),cpu_seconds=summary['cpu_seconds']))
        for row in map(json.loads,gzip.open(p/'assessments.jsonl.gz','rt')):
            elig=row['eligible'];ref=row['reference_loss'];zero=row['zero_reference'];i=row['expert'];s=row['capability']
            if i==0:
                au=audit[env,rule];au['capability_checks']+=1;au['eligible_checks']+=int(elig);au['candidate_checks']+=int(row['audit_candidate'])
                au['available_blocks_at_checks']+=int(row['audit_available']);au['joint_queries']+=int(row['audit_queried'])
                au['candidate_no_query']+=int(row['audit_candidate'] and not row['audit_queried'])
                au['exhausted_or_incomplete_checks']+=int(not row['audit_available']);au['stale_block_checks']+=int(row['audit_available'] and row['audit_age']>300)
            if row['audit_queried']: audit[env,rule]['expert_disagreements']+=int(row['discovery_audit_disagree']);audit[env,rule]['expert_audits']+=1
            if elig:
                u=uncertainty[env,rule];u['eligible']+=1
                u['reference_within_2SE_of_threshold']+=int(abs(ref-.5*zero)<=2*row['reference_se'])
                u['discovery_reference_within_2SE']+=int(abs(row['estimates'][1]-ref)<=2*row['standard_error'])
                u['mean_discovery_SE_sum']+=row['standard_error'];u['mean_reference_SE_sum']+=row['reference_se']
            for a in THRESHOLDS:
                truth='undefined' if zero is None else 'adequate' if ref<=a*zero else 'inadequate'
                for j,est in enumerate(ESTIMATORS):
                    st=row['statuses'][str(a)][j];value=row['estimates'][j];g=totals[env,rule,a,est]
                    g['states']+=1;g[st]+=1
                    confusion[env,rule,a,est,truth,st]+=1
                    if elig:
                        g['eligible']+=1;g['ref_'+truth]+=1
                        if st in ('adequate','inadequate'):g['definite']+=1
                        if st=='adequate':g['positive']+=1;g['true_positive' if truth=='adequate' else 'false_positive']+=1
                        if st=='inadequate':g['negative']+=1;g['false_negative_declaration' if truth=='adequate' else 'true_negative']+=1
                        if truth=='adequate' and st!='adequate':g['missed_adequate']+=1
                        g['abs_error']+=abs(value-ref);g['bias']+=value-ref;g['error_n']+=1
                        if j==3 and row['audit_queried']:g['audit_abs_error']+=abs(value-ref);g['audit_error_n']+=1
                        groups={'capability':str(s),'expert':str(i),'dormancy':str(row['dormant']),
                                'observation_age':age_bin(row['observation_age']),
                                'ema_model_update_age':age_bin(row['ema_model_update_age']),
                                'previous_assessment_model_age':age_bin(row['previous_model_update_age'])}
                        for kind,group in groups.items():
                            z=strata[env,rule,a,est,kind,group];z['n']+=1;z['abs_error']+=abs(value-ref);z['bias']+=value-ref
                            z['positive']+=int(st=='adequate');z['false_positive']+=int(st=='adequate' and truth=='inadequate')
                            z['reference_adequate']+=int(truth=='adequate');z['true_positive']+=int(st=='adequate' and truth=='adequate')
            # Paired population declarations reconstructed at expert1 (file order fixed).
            if i==0: previous=row
            else:
                assert previous['t']==row['t'] and previous['capability']==s
                if zero is not None:
                    for a in THRESHOLDS:
                        actual='covered' if min(previous['reference_loss'],ref)<=a*zero else 'uncovered'
                        for j,est in enumerate(ESTIMATORS):
                            states=[previous['statuses'][str(a)][j],row['statuses'][str(a)][j]]
                            status='covered' if 'adequate' in states else 'estimated_uncovered' if states==['inadequate']*2 else 'unresolved'
                            population[env,rule,a,est,actual,status]+=1
        for row in map(json.loads,gzip.open(p/'cached_ledger.jsonl.gz','rt')):
            cached[env,rule,row['status'],age_bin(row['model_update_age'])]+=1
        bs=json.loads((p/'boundaries.json').read_text());best_prior={};seen=set()
        for visit in range(12):
            before=next(x for x in bs if x['visit']==visit and x['when']=='before');after=next(x for x in bs if x['visit']==visit and x['when']=='after');s=before['capability']
            versions.append(dict(environment=env,initialization=ini,rule=rule,visit=visit,capability=s,recurrence=s in seen,
             zero_shot_best=before['best'][s],zero_shot_served=before['served'][s],end_best=after['best'][s],end_served=after['served'][s],
             progress_best=before['best'][s]-after['best'][s],serving_gap_before=before['served'][s]-before['best'][s],
             recurrence_forgetting=None if s not in best_prior else before['best'][s]-best_prior[s],
             unknown_loss_before=before['unknown_loss'],old_A_best_before=before['best'][0],new_A_best_before=before['best'][4],
             old_A_best_after=after['best'][0],new_A_best_after=after['best'][4]))
            best_prior[s]=min(best_prior.get(s,float('inf')),after['best'][s]);seen.add(s)
    table=[]
    for (env,rule,a,est),g in sorted(totals.items()):
        for key in ('positive','false_positive','true_positive','ref_adequate','ref_inadequate','negative','false_negative_declaration','eligible','definite','missed_adequate'):
            g[key] += 0
        row=dict(environment=env,rule=rule,threshold=a,estimator=est,**dict(g))
        row.update(mae=ratio(g['abs_error'],g['error_n']),signed_bias=ratio(g['bias'],g['error_n']),
          false_declaration_fraction=ratio(g['false_positive'],g['positive']),detection_fraction=ratio(g['true_positive'],g['ref_adequate']),
          incorrect_inadequate_fraction=ratio(g['false_negative_declaration'],g['negative']),coverage=ratio(g['definite'],g['eligible']),
          audit_queried_mae=ratio(g['audit_abs_error'],g['audit_error_n']))
        row['readiness_pass']=bool(g['eligible']>=20 and g['ref_adequate']>=10 and g['ref_inadequate']>=10 and g['positive']>=10 and row['false_declaration_fraction']<=.1 and row['detection_fraction']>=.5)
        table.append(row)
    csv_write(out/'estimators_by_environment.csv',table)
    csv_write(out/'confusion.csv',[dict(environment=k[0],rule=k[1],threshold=k[2],estimator=k[3],reference=k[4],declaration=k[5],count=v) for k,v in sorted(confusion.items())])
    csv_write(out/'strata.csv',[dict(environment=k[0],rule=k[1],threshold=k[2],estimator=k[3],stratum=k[4],group=k[5],**v,
        mae=v['abs_error']/v['n'],signed_bias=v['bias']/v['n']) for k,v in sorted(strata.items())])
    csv_write(out/'population_confusion.csv',[dict(environment=k[0],rule=k[1],threshold=k[2],estimator=k[3],reference=k[4],declaration=k[5],count=v) for k,v in sorted(population.items())])
    csv_write(out/'cached_model_age.csv',[dict(environment=k[0],rule=k[1],status=k[2],model_update_age=k[3],count=v) for k,v in sorted(cached.items())])
    csv_write(out/'audit_by_environment.csv',[dict(environment=k[0],rule=k[1],**v) for k,v in sorted(audit.items())])
    csv_write(out/'uncertainty.csv',[dict(environment=k[0],rule=k[1],**v) for k,v in sorted(uncertainty.items())])
    csv_write(out/'version_retention.csv',versions);csv_write(out/'runs.csv',runs)
    primary=[x for x in table if x['threshold']==.5];paired=[];aggregate=[];readiness={}
    for rule in ('sgd','agem'):
        subset=[x for x in primary if x['rule']==rule];baseline={x['environment']:x for x in subset if x['estimator']==ESTIMATORS[0]}
        for est in ESTIMATORS:
            selected=[x for x in subset if x['estimator']==est]
            for row in selected:
                base=baseline[row['environment']]
                paired.append(dict(environment=row['environment'],rule=rule,estimator=est,mae_difference_from_EMA=row['mae']-base['mae'],
                  coverage_difference_from_EMA=row['coverage']-base['coverage'],false_positive=row['false_positive'],positive=row['positive'],true_positive=row['true_positive'],reference_adequate=row['ref_adequate']))
            sums={key:sum(x.get(key,0) for x in selected) for key in ('positive','false_positive','true_positive','ref_adequate','negative','false_negative_declaration','eligible','definite')}
            aggregate.append(dict(rule=rule,estimator=est,environment_mean_mae=float(np.mean([x['mae'] for x in selected])),
              environment_mean_bias=float(np.mean([x['signed_bias'] for x in selected])),**sums,
              false_declaration_fraction=ratio(sums['false_positive'],sums['positive']),detection_fraction=ratio(sums['true_positive'],sums['ref_adequate']),
              coverage=ratio(sums['definite'],sums['eligible']),passed_environments=sum(x['readiness_pass'] for x in selected)))
        readiness[rule]={est:dict(passed_environments=sum(x['readiness_pass'] for x in subset if x['estimator']==est),
            gate=bool(sum(x['readiness_pass'] for x in subset if x['estimator']==est)>=4 and next(x for x in aggregate if x['rule']==rule and x['estimator']==est)['false_declaration_fraction'] is not None and next(x for x in aggregate if x['rule']==rule and x['estimator']==est)['false_declaration_fraction']<=.1)) for est in ESTIMATORS}
        readiness[rule]['B_improves_MAE_environments']=sum(x['mae_difference_from_EMA']<0 for x in paired if x['rule']==rule and x['estimator']==ESTIMATORS[1])
        readiness[rule]['audit_process_environments']=sum(v['joint_queries']>=20 for (env,r),v in audit.items() if r==rule)
    csv_write(out/'paired_estimators.csv',paired);csv_write(out/'primary_aggregate.csv',aggregate)
    recommend=all(readiness[r]['B_improves_MAE_environments']>=4 and readiness[r]['C_freshness']['gate'] for r in ('sgd','agem'))
    conclusions=dict(readiness=readiness,numerical_M4_policy_gate=recommend,primary=aggregate,independent_environments=6,trajectories=24,
       caveat='Infrastructure must also pass; development gates are not safety guarantees. D point errors mix audit and discovery according to the locked rule.')
    write_json(out/'findings.json',conclusions)
    # Scientific artifacts, not an interactive app.
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ri,rule in enumerate(('sgd','agem')):
        for item in aggregate:
            if item['rule']!=rule:continue
            x=item['detection_fraction'];y=item['false_declaration_fraction']
            if x is not None and y is not None:
                ax[ri].scatter(x,y,s=65,label=item['estimator']);ax[ri].annotate(item['estimator'][0],(x,y),xytext=(5,5),textcoords='offset points')
        ax[ri].axvline(.5,color='gray',ls=':');ax[ri].axhline(.1,color='gray',ls=':');ax[ri].set(xlim=(-.03,1.05),ylim=(-.03,1.05),xlabel='Detection of adequate eligible states',ylabel='False / all adequate declarations',title=rule.upper()+' · primary threshold')
        ax[ri].legend(fontsize=8,loc='upper right')
    fig.savefig(out/'accuracy_coverage.png',dpi=170);fig.savefig(out/'accuracy_coverage.pdf');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ri,rule in enumerate(('sgd','agem')):
        for j,est in enumerate(ESTIMATORS):
            vals=[x['mae'] for x in primary if x['rule']==rule and x['estimator']==est]
            ax[ri].scatter([j]*len(vals),vals,s=30,alpha=.65);ax[ri].plot([j-.2,j+.2],[np.mean(vals)]*2,color='black')
        ax[ri].set(xticks=range(4),xticklabels=['EMA','Discovery','Freshness','Audit'],ylabel='Loss-estimate MAE',title=rule.upper()+' · each dot is one environment')
    fig.savefig(out/'estimation_error.png',dpi=170);fig.savefig(out/'estimation_error.pdf');plt.close(fig)
    print(json.dumps(conclusions,indent=2))
if __name__=='__main__':main()
